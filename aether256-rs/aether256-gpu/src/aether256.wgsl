// Vendor-neutral 32-bit WGSL bitslice compute kernels for Aether-256 v1.0.0 (R=36).
// Runs identically on Vulkan, DirectX 12, and Metal (AMD, NVIDIA, Intel, Apple Silicon)
// using only standard WGSL u32/vec4<u32> bitwise operations and zero lookup tables.

struct State32 {
    lo: vec4<u32>, // [r3_lo, r2_lo, r1_lo, r0_lo] (lanes 0, 1)
    hi: vec4<u32>, // [r3_hi, r2_hi, r1_hi, r0_hi] (lanes 2, 3)
};

// 256-bit block represented as two vec4<u32> values (avoids DX12 FXC uint[8] codegen issues).
struct Block8 {
    lo: vec4<u32>, // words 0..3
    hi: vec4<u32>, // words 4..7
};

struct KernelUniforms {
    // 37 effective data round keys + 2 tweak-whitening keys = 39 States x 2 (lo, hi) = 78 vec4<u32>
    rks: array<vec4<u32>, 78>,
    // 32-byte tag_v (8 u32 words packed as 2 vec4<u32>)
    tag_v: array<vec4<u32>, 2>,
    // Kernel-specific parameters (see each entry point)
    params: vec4<u32>,
    // Reserved / auxiliary parameters
    extra: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: KernelUniforms;

fn sub_nibbles_vec4(s: vec4<u32>) -> vec4<u32> {
    let x3 = s.x;
    let x2 = s.y;
    let x1 = s.z;
    let x0 = s.w;
    let x1n = ~x1;
    let p0 = x0 & x3;
    let p1 = x1n & x2;
    let u0 = x0 ^ x1n;
    let v0 = x2 ^ x3;
    let q0 = p1 & x0;
    let q1 = p0 & x1n;
    let q2 = (p1 ^ x0) & v0;
    let q3 = (p0 ^ u0) & v0;
    let y0 = u0 ^ p1 ^ q1;
    let y1_raw = x1n ^ p0 ^ q0;
    let y2 = y0 ^ x3 ^ p0 ^ q2;
    let y3 = y1_raw ^ x2 ^ q3;
    let y1 = ~y1_raw;
    return vec4<u32>(y3, y2, y1, y0);
}

fn sub_nibbles(s: State32) -> State32 {
    return State32(sub_nibbles_vec4(s.lo), sub_nibbles_vec4(s.hi));
}

fn rot16_l_vec4(v: vec4<u32>, k: u32) -> vec4<u32> {
    let shl = vec4<u32>(k);
    let shr = vec4<u32>(16u - k);
    return ((v << shl) & vec4<u32>(0xFFFFu)) | (v >> shr);
}

fn shift_y(s: State32) -> State32 {
    let l0 = s.lo & vec4<u32>(0xFFFFu);
    let l1 = rot16_l_vec4(s.lo >> vec4<u32>(16u), 4u);
    let l2 = rot16_l_vec4(s.hi & vec4<u32>(0xFFFFu), 8u);
    let l3 = rot16_l_vec4(s.hi >> vec4<u32>(16u), 12u);
    return State32(l0 | (l1 << vec4<u32>(16u)), l2 | (l3 << vec4<u32>(16u)));
}

fn shift_z(s: State32) -> State32 {
    let out_lo = (s.lo & vec4<u32>(0x0000FFFFu))
        | ((s.lo << vec4<u32>(1u)) & vec4<u32>(0xEEEE0000u))
        | ((s.lo >> vec4<u32>(3u)) & vec4<u32>(0x11110000u));
    let out_hi = ((s.hi << vec4<u32>(2u)) & vec4<u32>(0x0000CCCCu))
        | ((s.hi >> vec4<u32>(2u)) & vec4<u32>(0x00003333u))
        | ((s.hi << vec4<u32>(3u)) & vec4<u32>(0x88880000u))
        | ((s.hi >> vec4<u32>(1u)) & vec4<u32>(0x77770000u));
    return State32(out_lo, out_hi);
}

fn mul_alpha(s: State32) -> State32 {
    return State32(
        vec4<u32>(s.lo.y, s.lo.z, s.lo.w ^ s.lo.x, s.lo.x),
        vec4<u32>(s.hi.y, s.hi.z, s.hi.w ^ s.hi.x, s.hi.x),
    );
}

fn swap16_vec4(v: vec4<u32>) -> vec4<u32> {
    return (v << vec4<u32>(16u)) | (v >> vec4<u32>(16u));
}

fn mix_x(s: State32) -> State32 {
    let a = mul_alpha(s);
    let b = mul_alpha(a);
    let c_lo = a.lo ^ b.lo;
    let c_hi = a.hi ^ b.hi;
    let out_lo = s.lo ^ swap16_vec4(a.lo) ^ b.hi ^ swap16_vec4(c_hi);
    let out_hi = s.hi ^ swap16_vec4(a.hi) ^ b.lo ^ swap16_vec4(c_lo);
    return State32(out_lo, out_hi);
}

fn mul7_vec4(w: vec4<u32>) -> vec4<u32> {
    return (w & vec4<u32>(0x01010101u))
        | ((w & vec4<u32>(0x08080808u)) << vec4<u32>(2u))
        | ((w & vec4<u32>(0x20202020u)) >> vec4<u32>(2u))
        | ((w & vec4<u32>(0x00400040u)) << vec4<u32>(4u))
        | ((w & vec4<u32>(0x04000400u)) >> vec4<u32>(4u))
        | ((w & vec4<u32>(0x02020202u)) << vec4<u32>(6u))
        | ((w & vec4<u32>(0x80808080u)) >> vec4<u32>(6u))
        | ((w & vec4<u32>(0x00100010u)) << vec4<u32>(8u))
        | ((w & vec4<u32>(0x10001000u)) >> vec4<u32>(8u))
        | ((w & vec4<u32>(0x00040004u)) << vec4<u32>(12u))
        | ((w & vec4<u32>(0x40004000u)) >> vec4<u32>(12u));
}

fn tweak_step(t: State32) -> State32 {
    let m_lo = mul7_vec4(t.lo);
    let m_hi = mul7_vec4(t.hi);
    let l0 = rot16_l_vec4(m_lo & vec4<u32>(0xFFFFu), 1u);
    let l1 = rot16_l_vec4(m_lo >> vec4<u32>(16u), 2u);
    let l2 = rot16_l_vec4(m_hi & vec4<u32>(0xFFFFu), 3u);
    let l3 = rot16_l_vec4(m_hi >> vec4<u32>(16u), 5u);
    let p = State32(l3 | (l2 << vec4<u32>(16u)), l0 | (l1 << vec4<u32>(16u)));

    let m1 = mul_alpha(p);
    let m2 = mul_alpha(m1);
    let m3 = mul_alpha(m2);
    let m5 = mul_alpha(mul_alpha(m3));

    let r_lo = (m1.lo & vec4<u32>(0x0000FFFFu)) | (m2.lo & vec4<u32>(0xFFFF0000u));
    let r_hi = (m3.hi & vec4<u32>(0x0000FFFFu)) | (m5.hi & vec4<u32>(0xFFFF0000u));
    let b = (r_hi >> vec4<u32>(28u)) & vec4<u32>(1u);
    let tap = vec4<u32>(b.x, b.x ^ b.y, b.w, b.x ^ b.z);
    return State32(r_lo ^ tap, r_hi);
}

fn tweak_whiten(t_in: State32) -> State32 {
    var t = State32(t_in.lo ^ u.rks[74u], t_in.hi ^ u.rks[75u]);
    t = mix_x(shift_y(sub_nibbles(t)));
    t = State32(t.lo ^ u.rks[76u], t.hi ^ u.rks[77u]);
    return mix_x(shift_z(sub_nibbles(t)));
}

fn pack_plane8(w: u32, p: u32) -> u32 {
    var t = (w >> p) & 0x11111111u;
    t = (t | (t >> 3u)) & 0x03030303u;
    t = (t | (t >> 6u)) & 0x000F000Fu;
    return (t | (t >> 12u)) & 0xFFu;
}

fn pack_plane_u32(w0: u32, w1: u32, w2: u32, w3: u32, p: u32) -> u32 {
    return pack_plane8(w0, p)
        | (pack_plane8(w1, p) << 8u)
        | (pack_plane8(w2, p) << 16u)
        | (pack_plane8(w3, p) << 24u);
}

fn pack_block(b: Block8) -> State32 {
    let lo = vec4<u32>(
        pack_plane_u32(b.lo.x, b.lo.y, b.lo.z, b.lo.w, 3u),
        pack_plane_u32(b.lo.x, b.lo.y, b.lo.z, b.lo.w, 2u),
        pack_plane_u32(b.lo.x, b.lo.y, b.lo.z, b.lo.w, 1u),
        pack_plane_u32(b.lo.x, b.lo.y, b.lo.z, b.lo.w, 0u),
    );
    let hi = vec4<u32>(
        pack_plane_u32(b.hi.x, b.hi.y, b.hi.z, b.hi.w, 3u),
        pack_plane_u32(b.hi.x, b.hi.y, b.hi.z, b.hi.w, 2u),
        pack_plane_u32(b.hi.x, b.hi.y, b.hi.z, b.hi.w, 1u),
        pack_plane_u32(b.hi.x, b.hi.y, b.hi.z, b.hi.w, 0u),
    );
    return State32(lo, hi);
}

fn unpack_plane8(b: u32) -> u32 {
    var t = b & 0xFFu;
    t = (t | (t << 12u)) & 0x000F000Fu;
    t = (t | (t << 6u)) & 0x03030303u;
    return (t | (t << 3u)) & 0x11111111u;
}

fn unpack_word(planes: vec4<u32>, byte_shift: u32) -> u32 {
    let r3 = (planes.x >> byte_shift) & 0xFFu;
    let r2 = (planes.y >> byte_shift) & 0xFFu;
    let r1 = (planes.z >> byte_shift) & 0xFFu;
    let r0 = (planes.w >> byte_shift) & 0xFFu;
    return unpack_plane8(r0)
        | (unpack_plane8(r1) << 1u)
        | (unpack_plane8(r2) << 2u)
        | (unpack_plane8(r3) << 3u);
}

fn unpack_block(s: State32) -> Block8 {
    return Block8(
        vec4<u32>(
            unpack_word(s.lo, 0u),
            unpack_word(s.lo, 8u),
            unpack_word(s.lo, 16u),
            unpack_word(s.lo, 24u),
        ),
        vec4<u32>(
            unpack_word(s.hi, 0u),
            unpack_word(s.hi, 8u),
            unpack_word(s.hi, 16u),
            unpack_word(s.hi, 24u),
        ),
    );
}

fn encrypt_state(t_in: State32, s_in: State32) -> State32 {
    var t = tweak_whiten(t_in);
    var s = s_in;

    for (var pair: u32 = 0u; pair < 17u; pair = pair + 1u) {
        let r_even = pair * 2u;
        s.lo = s.lo ^ u.rks[r_even * 2u] ^ t.lo;
        s.hi = s.hi ^ u.rks[r_even * 2u + 1u];
        s = mix_x(shift_y(sub_nibbles(s)));
        t = tweak_step(t);

        let r_odd = r_even + 1u;
        s.lo = s.lo ^ u.rks[r_odd * 2u] ^ t.lo;
        s.hi = s.hi ^ u.rks[r_odd * 2u + 1u];
        s = mix_x(shift_z(sub_nibbles(s)));
        t = tweak_step(t);
    }

    // Round 34 (even, with MixX)
    s.lo = s.lo ^ u.rks[68u] ^ t.lo;
    s.hi = s.hi ^ u.rks[69u];
    s = mix_x(shift_y(sub_nibbles(s)));
    t = tweak_step(t);

    // Round 35 (odd, final round omits MixX)
    s.lo = s.lo ^ u.rks[70u] ^ t.lo;
    s.hi = s.hi ^ u.rks[71u];
    s = shift_z(sub_nibbles(s));
    t = tweak_step(t);

    // Final whitening (Round 36)
    s.lo = s.lo ^ u.rks[72u] ^ t.lo;
    s.hi = s.hi ^ u.rks[73u];
    return s;
}

// =========================================================================
// Kernel 1: In-place tweakable CTR XOR (`@workgroup_size(256)`)
//   params = [n_blocks, base_blk_lo, base_blk_hi, wg_x]
// =========================================================================
@group(0) @binding(1) var<storage, read_write> ctr_data: array<u32>;

@compute @workgroup_size(256)
fn ctr_xor_kernel(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let gid = global_id.y * (u.params.w * 256u) + global_id.x;
    if (gid >= u.params.x) {
        return;
    }

    let pt = Block8(u.tag_v[0], u.tag_v[1]);
    let lo = u.params.y + gid;
    let carry = select(0u, 1u, lo < u.params.y);
    let hi = u.params.z + carry;
    let tw = Block8(
        vec4<u32>(pt.lo.x ^ lo, pt.lo.y ^ hi, pt.lo.z, pt.lo.w),
        pt.hi,
    );

    let ks = unpack_block(encrypt_state(pack_block(tw), pack_block(pt)));
    let base = gid * 8u;
    ctr_data[base + 0u] = ctr_data[base + 0u] ^ ks.lo.x;
    ctr_data[base + 1u] = ctr_data[base + 1u] ^ ks.lo.y;
    ctr_data[base + 2u] = ctr_data[base + 2u] ^ ks.lo.z;
    ctr_data[base + 3u] = ctr_data[base + 3u] ^ ks.lo.w;
    ctr_data[base + 4u] = ctr_data[base + 4u] ^ ks.hi.x;
    ctr_data[base + 5u] = ctr_data[base + 5u] ^ ks.hi.y;
    ctr_data[base + 6u] = ctr_data[base + 6u] ^ ks.hi.z;
    ctr_data[base + 7u] = ctr_data[base + 7u] ^ ks.hi.w;
}

// =========================================================================
// Kernel 2: Zero-copy TDM leaf compression (`@workgroup_size(256)`)
//   params = [n_leaves, ad_len, pt_len, wg_x]
// =========================================================================
@group(0) @binding(2) var<storage, read> ad_buf: array<u32>;
@group(0) @binding(3) var<storage, read> pt_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> leaves_out: array<u32>;

fn read_stream_byte(pos: u32, ad_len: u32, total_len: u32) -> u32 {
    if (pos < ad_len) {
        return (ad_buf[pos >> 2u] >> ((pos & 3u) * 8u)) & 0xFFu;
    }
    if (pos < total_len) {
        let p = pos - ad_len;
        return (pt_buf[p >> 2u] >> ((p & 3u) * 8u)) & 0xFFu;
    }
    if (pos == total_len) {
        return 0x80u;
    }
    return 0u;
}

fn read_stream_word(bp: u32, ad_len: u32, total_len: u32) -> u32 {
    return read_stream_byte(bp, ad_len, total_len)
        | (read_stream_byte(bp + 1u, ad_len, total_len) << 8u)
        | (read_stream_byte(bp + 2u, ad_len, total_len) << 16u)
        | (read_stream_byte(bp + 3u, ad_len, total_len) << 24u);
}

@compute @workgroup_size(256)
fn tdm_leaves_kernel(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let gid = global_id.y * (u.params.w * 256u) + global_id.x;
    if (gid >= u.params.x) {
        return;
    }

    let ad_len = u.params.y;
    let pt_len = u.params.z;
    let total_len = ad_len + pt_len;
    let byte_pos = gid * 64u;

    var left_b: Block8;
    var right_b: Block8;

    if (byte_pos >= ad_len && ((byte_pos - ad_len) & 3u) == 0u && (byte_pos - ad_len + 64u) <= pt_len) {
        let wbase = (byte_pos - ad_len) >> 2u;
        left_b = Block8(
            vec4<u32>(pt_buf[wbase + 0u], pt_buf[wbase + 1u], pt_buf[wbase + 2u], pt_buf[wbase + 3u]),
            vec4<u32>(pt_buf[wbase + 4u], pt_buf[wbase + 5u], pt_buf[wbase + 6u], pt_buf[wbase + 7u]),
        );
        right_b = Block8(
            vec4<u32>(pt_buf[wbase + 8u], pt_buf[wbase + 9u], pt_buf[wbase + 10u], pt_buf[wbase + 11u]),
            vec4<u32>(pt_buf[wbase + 12u], pt_buf[wbase + 13u], pt_buf[wbase + 14u], pt_buf[wbase + 15u]),
        );
    } else {
        left_b = Block8(
            vec4<u32>(
                read_stream_word(byte_pos + 0u, ad_len, total_len),
                read_stream_word(byte_pos + 4u, ad_len, total_len),
                read_stream_word(byte_pos + 8u, ad_len, total_len),
                read_stream_word(byte_pos + 12u, ad_len, total_len),
            ),
            vec4<u32>(
                read_stream_word(byte_pos + 16u, ad_len, total_len),
                read_stream_word(byte_pos + 20u, ad_len, total_len),
                read_stream_word(byte_pos + 24u, ad_len, total_len),
                read_stream_word(byte_pos + 28u, ad_len, total_len),
            ),
        );
        right_b = Block8(
            vec4<u32>(
                read_stream_word(byte_pos + 32u, ad_len, total_len),
                read_stream_word(byte_pos + 36u, ad_len, total_len),
                read_stream_word(byte_pos + 40u, ad_len, total_len),
                read_stream_word(byte_pos + 44u, ad_len, total_len),
            ),
            vec4<u32>(
                read_stream_word(byte_pos + 48u, ad_len, total_len),
                read_stream_word(byte_pos + 52u, ad_len, total_len),
                read_stream_word(byte_pos + 56u, ad_len, total_len),
                read_stream_word(byte_pos + 60u, ad_len, total_len),
            ),
        );
    }

    let enc = unpack_block(encrypt_state(pack_block(left_b), pack_block(right_b)));
    let out_lo = enc.lo ^ right_b.lo;
    let out_hi = enc.hi ^ right_b.hi;
    let obase = gid * 8u;
    leaves_out[obase + 0u] = out_lo.x;
    leaves_out[obase + 1u] = out_lo.y;
    leaves_out[obase + 2u] = out_lo.z;
    leaves_out[obase + 3u] = out_lo.w;
    leaves_out[obase + 4u] = out_hi.x;
    leaves_out[obase + 5u] = out_hi.y;
    leaves_out[obase + 6u] = out_hi.z;
    leaves_out[obase + 7u] = out_hi.w;
}

// =========================================================================
// Kernel 3: TDM binary-tree pair reduction (`@workgroup_size(256)`)
//   params = [pairs, odd_flag, total_in_nodes, wg_x]
// =========================================================================
@group(0) @binding(5) var<storage, read> nodes_in: array<u32>;
@group(0) @binding(6) var<storage, read_write> nodes_out: array<u32>;

@compute @workgroup_size(256)
fn tdm_pairs_kernel(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let gid = global_id.y * (u.params.w * 256u) + global_id.x;
    let pairs = u.params.x;

    if (gid < pairs) {
        let ibase = gid * 16u;
        let left_b = Block8(
            vec4<u32>(nodes_in[ibase + 0u], nodes_in[ibase + 1u], nodes_in[ibase + 2u], nodes_in[ibase + 3u]),
            vec4<u32>(nodes_in[ibase + 4u], nodes_in[ibase + 5u], nodes_in[ibase + 6u], nodes_in[ibase + 7u]),
        );
        let right_b = Block8(
            vec4<u32>(nodes_in[ibase + 8u], nodes_in[ibase + 9u], nodes_in[ibase + 10u], nodes_in[ibase + 11u]),
            vec4<u32>(nodes_in[ibase + 12u], nodes_in[ibase + 13u], nodes_in[ibase + 14u], nodes_in[ibase + 15u]),
        );
        let enc = unpack_block(encrypt_state(pack_block(left_b), pack_block(right_b)));
        let out_lo = enc.lo ^ right_b.lo;
        let out_hi = enc.hi ^ right_b.hi;
        let obase = gid * 8u;
        nodes_out[obase + 0u] = out_lo.x;
        nodes_out[obase + 1u] = out_lo.y;
        nodes_out[obase + 2u] = out_lo.z;
        nodes_out[obase + 3u] = out_lo.w;
        nodes_out[obase + 4u] = out_hi.x;
        nodes_out[obase + 5u] = out_hi.y;
        nodes_out[obase + 6u] = out_hi.z;
        nodes_out[obase + 7u] = out_hi.w;
    }

    if (gid == 0u && u.params.y != 0u) {
        let src = (u.params.z - 1u) * 8u;
        let dst = pairs * 8u;
        for (var j: u32 = 0u; j < 8u; j = j + 1u) {
            nodes_out[dst + j] = nodes_in[src + j];
        }
    }
}
