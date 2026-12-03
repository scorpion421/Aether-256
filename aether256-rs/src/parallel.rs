//! Zero-dependency scoped multi-threaded CPU dispatcher (`std`-gated, `no_std` passthrough).
//!
//! Under `std`, large bulk workloads (`CTR`, `Aether-SIV-256` TDM tree compression, and
//! `Aether-Wide-256` sector batches) are partitioned across a lazily initialized persistent
//! worker pool using only Rust's standard library (`std::sync` + `std::thread`).
//! Worker thread creation errors are handled safely without deadlocking, and [`shutdown_pool`]
//! cleanly joins all background threads (e.g. before dynamic DLL unload / `FreeLibrary`).
//! Under `no_std` or `alloc`-only builds, all calls execute inline on the calling thread.

#[cfg(feature = "std")]
mod imp {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;

    const MAX_POOL_THREADS: usize = 64;
    static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

    #[inline]
    fn hw_threads() -> usize {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, MAX_POOL_THREADS)
    }

    /// Return the configured maximum thread count (`0` means automatic hardware parallelism).
    pub fn max_threads() -> usize {
        MAX_THREADS.load(Ordering::Relaxed)
    }

    /// Set the maximum thread count (`0` = auto, `1` = force single-threaded, `N >= 2` = cap to `N`).
    pub fn set_max_threads(threads: usize) {
        MAX_THREADS.store(threads, Ordering::Relaxed);
    }

    /// Return the effective active thread count (`>= 1`).
    pub fn active_threads() -> usize {
        let hw = hw_threads();
        let cfg = MAX_THREADS.load(Ordering::Relaxed);
        if cfg == 0 {
            hw
        } else {
            cfg.min(hw)
        }
    }

    type TrampolineFn = unsafe fn(*const (), *mut u8, usize, usize);

    #[derive(Clone, Copy)]
    struct TaskSlot {
        run_fn: Option<TrampolineFn>,
        func_ptr: *const (),
        data_ptr: *mut u8,
        len: usize,
        elem_offset: usize,
    }

    // SAFETY: TaskSlot is only populated during a scoped dispatch where `T: Send`, `F: Sync`,
    // each worker receives a disjoint `&mut [T]` slice, and the calling thread blocks until
    // all workers have completed before any references end.
    unsafe impl Send for TaskSlot {}
    unsafe impl Sync for TaskSlot {}

    impl TaskSlot {
        const EMPTY: Self = Self {
            run_fn: None,
            func_ptr: core::ptr::null(),
            data_ptr: core::ptr::null_mut(),
            len: 0,
            elem_offset: 0,
        };
    }

    struct DispatchState {
        generation: u64,
        active_workers: usize,
        shutdown: bool,
        slots: Vec<TaskSlot>,
    }

    struct DoneState {
        remaining: usize,
        panicked: bool,
    }

    struct SharedPool {
        dispatch: Mutex<DispatchState>,
        start_cv: Condvar,
        done: Mutex<DoneState>,
        done_cv: Condvar,
    }

    struct ThreadPool {
        dispatch_lock: Mutex<()>,
        shared: Arc<SharedPool>,
        handles: Mutex<Vec<thread::JoinHandle<()>>>,
        num_workers: usize,
    }

    impl ThreadPool {
        fn new() -> Self {
            let target = hw_threads().saturating_sub(1);
            let shared = Arc::new(SharedPool {
                dispatch: Mutex::new(DispatchState {
                    generation: 0,
                    active_workers: 0,
                    shutdown: false,
                    slots: vec![TaskSlot::EMPTY; target],
                }),
                start_cv: Condvar::new(),
                done: Mutex::new(DoneState {
                    remaining: 0,
                    panicked: false,
                }),
                done_cv: Condvar::new(),
            });

            // Only count threads that actually spawned successfully; never assign work to
            // unspawned workers (prevents infinite wait on OS thread exhaustion).
            let mut handles = Vec::with_capacity(target);
            for _ in 0..target {
                let worker_id = handles.len();
                let shared_w = Arc::clone(&shared);
                match thread::Builder::new()
                    .name(format!("aether256-w{worker_id}"))
                    .spawn(move || worker_loop(worker_id, shared_w))
                {
                    Ok(handle) => handles.push(handle),
                    Err(_) => break,
                }
            }
            let spawned = handles.len();
            if spawned < target {
                let mut disp = match shared.dispatch.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                disp.slots.truncate(spawned);
            }

            Self {
                dispatch_lock: Mutex::new(()),
                shared,
                handles: Mutex::new(handles),
                num_workers: spawned,
            }
        }
    }

    static GLOBAL_POOL: Mutex<Option<Arc<ThreadPool>>> = Mutex::new(None);

    fn get_pool() -> Arc<ThreadPool> {
        let mut guard = match GLOBAL_POOL.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        if let Some(pool) = guard.as_ref() {
            return Arc::clone(pool);
        }
        let pool = Arc::new(ThreadPool::new());
        *guard = Some(Arc::clone(&pool));
        pool
    }

    /// Gracefully stop and join all persistent worker threads.
    ///
    /// Safe to call repeatedly or before unloading a dynamically linked library (`FreeLibrary`).
    /// Subsequent parallel operations will lazily recreate the worker pool if needed.
    pub fn shutdown_pool() {
        let pool_opt = {
            let mut guard = match GLOBAL_POOL.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            guard.take()
        };

        if let Some(pool) = pool_opt {
            // Wait for any active scoped dispatch on this pool to complete first.
            let _dispatch_guard = match pool.dispatch_lock.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            {
                let mut disp = match pool.shared.dispatch.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                disp.shutdown = true;
                disp.active_workers = 0;
                pool.shared.start_cv.notify_all();
            }
            drop(_dispatch_guard);

            let handles: Vec<thread::JoinHandle<()>> = {
                let mut h = match pool.handles.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                core::mem::take(&mut *h)
            };
            for handle in handles {
                let _ = handle.join();
            }
        }
    }

    fn worker_loop(worker_id: usize, shared: Arc<SharedPool>) {
        let mut seen_gen = 0u64;
        loop {
            let slot = {
                let mut guard = match shared.dispatch.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                while guard.generation == seen_gen && !guard.shutdown {
                    guard = match shared.start_cv.wait(guard) {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                }
                if guard.shutdown {
                    return;
                }
                seen_gen = guard.generation;
                if worker_id < guard.active_workers {
                    guard.slots[worker_id]
                } else {
                    continue;
                }
            };

            let res = catch_unwind(AssertUnwindSafe(|| {
                if let Some(run_fn) = slot.run_fn {
                    // SAFETY: Guaranteed valid for the duration of this dispatch by ScopeJoinGuard.
                    unsafe {
                        run_fn(slot.func_ptr, slot.data_ptr, slot.len, slot.elem_offset);
                    }
                }
            }));

            let mut done = match shared.done.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            if res.is_err() {
                done.panicked = true;
            }
            done.remaining -= 1;
            if done.remaining == 0 {
                shared.done_cv.notify_one();
            }
        }
    }

    struct ScopeJoinGuard<'a> {
        shared: &'a SharedPool,
        active: bool,
    }

    impl<'a> ScopeJoinGuard<'a> {
        fn join_and_clear(&mut self) -> bool {
            if !self.active {
                return false;
            }
            let panicked = {
                let mut done = match self.shared.done.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                while done.remaining > 0 {
                    done = match self.shared.done_cv.wait(done) {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                }
                done.panicked
            };
            {
                let mut disp = match self.shared.dispatch.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                let n = disp.active_workers;
                for slot in disp.slots.iter_mut().take(n) {
                    *slot = TaskSlot::EMPTY;
                }
                disp.active_workers = 0;
            }
            self.active = false;
            panicked
        }
    }

    impl Drop for ScopeJoinGuard<'_> {
        fn drop(&mut self) {
            let _ = self.join_and_clear();
        }
    }

    unsafe fn invoke_chunk<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        func_ptr: *const (),
        data_ptr: *mut u8,
        len: usize,
        elem_offset: usize,
    ) {
        let f = &*(func_ptr as *const F);
        let slice = core::slice::from_raw_parts_mut(data_ptr as *mut T, len);
        f(elem_offset, slice);
    }

    /// Partition `slice` into disjoint aligned chunks and process them across available CPU threads.
    pub(crate) fn parallel_for_mut_chunks<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        slice: &mut [T],
        chunk_align: usize,
        min_total: usize,
        min_per_thread: usize,
        f: F,
    ) {
        let threads = active_threads();
        if threads <= 1 || slice.len() < min_total || chunk_align == 0 {
            f(0, slice);
            return;
        }

        let unit_min = min_per_thread.max(chunk_align);
        let total_units = slice.len() / chunk_align;
        let desired = (slice.len() / unit_min).min(threads).min(total_units);
        if desired <= 1 {
            f(0, slice);
            return;
        }

        let pool = get_pool();
        let max_k = pool.num_workers + 1;
        let k = desired.min(max_k);
        if k <= 1 {
            f(0, slice);
            return;
        }

        // If another caller thread is already saturating the pool, execute inline to avoid
        // deadlocks on nested parallel calls and avoid thread oversubscription.
        let _dispatch_guard = match pool.dispatch_lock.try_lock() {
            Ok(g) => g,
            Err(_) => {
                f(0, slice);
                return;
            }
        };

        // Guard against a concurrent `shutdown_pool()` call that raced right after `get_pool()`.
        {
            let disp = match pool.shared.dispatch.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            if disp.shutdown {
                drop(disp);
                drop(_dispatch_guard);
                f(0, slice);
                return;
            }
        }

        let base_units = total_units / k;
        let extra_units = total_units % k;

        let mut chunks: Vec<(usize, &mut [T])> = Vec::with_capacity(k);
        let mut rest = slice;
        let mut elem_off = 0usize;
        for i in 0..(k - 1) {
            let take = (base_units + usize::from(i < extra_units)) * chunk_align;
            let (head, tail) = rest.split_at_mut(take);
            chunks.push((elem_off, head));
            elem_off += take;
            rest = tail;
        }
        chunks.push((elem_off, rest));

        let mut iter = chunks.into_iter();
        let (off0, chunk0) = iter.next().unwrap();

        let worker_count = k - 1;
        {
            let mut done = match pool.shared.done.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            done.remaining = worker_count;
            done.panicked = false;
        }
        {
            let mut disp = match pool.shared.dispatch.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            let f_ptr = (&f as *const F) as *const ();
            for (w_idx, (off, chunk)) in iter.enumerate() {
                disp.slots[w_idx] = TaskSlot {
                    run_fn: Some(invoke_chunk::<T, F>),
                    func_ptr: f_ptr,
                    data_ptr: chunk.as_mut_ptr() as *mut u8,
                    len: chunk.len(),
                    elem_offset: off,
                };
            }
            disp.active_workers = worker_count;
            disp.generation = disp.generation.wrapping_add(1);
            pool.shared.start_cv.notify_all();
        }

        let mut join_guard = ScopeJoinGuard {
            shared: &pool.shared,
            active: true,
        };

        f(off0, chunk0);

        let worker_panicked = join_guard.join_and_clear();
        if worker_panicked {
            panic!("aether256 parallel worker panicked");
        }
    }
}

#[cfg(not(feature = "std"))]
mod imp {
    /// Return the configured maximum thread count (always `1` without `std`).
    pub fn max_threads() -> usize {
        1
    }

    /// Set the maximum thread count (no-op without `std`).
    pub fn set_max_threads(_threads: usize) {}

    /// Return the effective active thread count (always `1` without `std`).
    pub fn active_threads() -> usize {
        1
    }

    /// Gracefully shut down the worker pool (no-op without `std`).
    pub fn shutdown_pool() {}

    #[inline]
    pub(crate) fn parallel_for_mut_chunks<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        slice: &mut [T],
        _chunk_align: usize,
        _min_total: usize,
        _min_per_thread: usize,
        f: F,
    ) {
        f(0, slice);
    }
}

pub use imp::{active_threads, max_threads, set_max_threads, shutdown_pool};
pub(crate) use imp::parallel_for_mut_chunks;
