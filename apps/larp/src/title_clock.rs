//! Boot-only title clock adjustments for the Series X 1.0.2.1 image.

// Floor loads in the shared timer step and in its inlined counterpart.
// The original fallback is 0x3d088889 (33.333 ms).
const FLOOR_LOADS: [(usize, [u8; 8]); 6] = [
    (0x222605a, [0xc5, 0xfa, 0x10, 0x25, 0xe2, 0x37, 0x62, 0x04]),
    (0x222607d, [0xc5, 0xfa, 0x10, 0x0d, 0xdb, 0x15, 0x62, 0x04]),
    (0x222609c, [0xc5, 0xfa, 0x10, 0x1d, 0xbc, 0x15, 0x62, 0x04]),
    (0x2226854, [0xc5, 0xfa, 0x10, 0x0d, 0xe8, 0x2f, 0x62, 0x04]),
    (0x2226867, [0xc5, 0xfa, 0x10, 0x0d, 0xf1, 0x0d, 0x62, 0x04]),
    (0x2226880, [0xc5, 0xfa, 0x10, 0x0d, 0xd8, 0x0d, 0x62, 0x04]),
];
const MICROSECOND: usize = 0x5fc_6f00;

pub fn install(hash: &str, base: usize) -> anyhow::Result<()> {
    if std::env::var_os("LARP_UNCAPPED").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    anyhow::ensure!(
        hash == larp_game::KNOWN_BUILDS[0].blake3,
        "LARP_UNCAPPED requires the Series X 1.0.2.1 title"
    );
    // SAFETY: the build hash identifies this idle mapped image.
    let floor = unsafe { ((base + MICROSECOND) as *const f32).read() };
    anyhow::ensure!(floor == 0.000_001, "uncapped timer constant differs");
    for (rva, old) in FLOOR_LOADS {
        let mut new = old;
        let displacement = (MICROSECOND - (rva + old.len())) as i32;
        new[4..].copy_from_slice(&displacement.to_le_bytes());
        // SAFETY: the loader verifies the entire instruction. An error
        // stops startup before the title can execute a partial patch.
        unsafe { larp_loader::patch(base + rva, &old, &new) }?;
    }
    larp_gpu::frame::enable_uncapped();
    tracing::info!("uncapped frame events and one-microsecond simulation floor enabled");
    Ok(())
}
