//! Compact document IDs in candidate replies, preserving legacy large IDs.
pub const COMPACT_FLAG: u32 = 1 << 31;
pub const ID_BYTES: usize = 4;
pub const HIT_BYTES: usize = ID_BYTES + size_of::<f32>();
pub const LEGACY_ID_BYTES: usize = size_of::<i64>();

pub fn fits(id: i64) -> bool {
    u32::try_from(id).is_ok()
}
pub fn append_id(out: &mut Vec<u8>, id: i64, compact: bool) -> anyhow::Result<()> {
    if compact {
        out.extend(u32::try_from(id)?.to_le_bytes());
    } else {
        out.extend(id.to_le_bytes());
    }
    Ok(())
}
pub fn decode_id(bytes: &[u8], compact: bool) -> i64 {
    if compact {
        i64::from(u32::from_le_bytes(bytes.try_into().unwrap()))
    } else {
        i64::from_le_bytes(bytes.try_into().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_ids_cover_unsigned_range_without_truncation() {
        let mut out = Vec::new();
        append_id(&mut out, i64::from(u32::MAX), true).unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(decode_id(&out, true), i64::from(u32::MAX));
        assert!(append_id(&mut out, 1i64 << 32, true).is_err());
        assert!(append_id(&mut out, -1, true).is_err());
    }
}
