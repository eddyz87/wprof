use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use object::elf;
use object::read::elf::{ElfFile, FileHeader, Rel, Rela, SectionHeader};
use object::{
    File,
    Object, ObjectKind, ObjectSection, ObjectSymbol,
    SectionIndex, SymbolIndex, SymbolSection,
};

const TOMBSTONE: u64 = u64::MAX - 1;

#[derive(Debug)]
pub(super) struct SortedRelocationMap<'a> {
    rel: Vec<RelEntry>,
    rela: Vec<RelaEntry>,
    file: &'a File<'a>,
    section_bases: &'a [Option<u64>],
    relocatable: bool,
    path: &'a Path,
    section_name: &'static str,
    failed_resolutions: AtomicUsize,
}

#[derive(Debug)]
struct RelEntry {
    r_offset: u64,
    r_info: u64,
}

#[derive(Debug)]
struct RelaEntry {
    r_offset: u64,
    r_info: u64,
    r_addend: i64,
}

fn collect_relocations<Elf: FileHeader>(
    file: &ElfFile<'_, Elf>,
    mut index: SectionIndex,
) -> (Vec<RelEntry>, Vec<RelaEntry>) {
    let mut rel = Vec::new();
    let mut rela = Vec::new();
    let endian = file.endian();
    let data = file.data();
    // Use ELF64 r_info throughout. ELF32 puts the type in the low 8 bits.
    let info64 = |info: u64| {
        if Elf::is_type_64_sized() { info } else { ((info >> 8) << 32) | (info & 0xff) }
    };
    // R_X86_64_NONE and R_AARCH64_NONE both have type zero. Skip those records.
    // If a reservation fails, the vector can still grow as records are added.
    while let Some(next) = file.elf_relocation_sections().get(index) {
        index = next;
        let Ok(header) = file.elf_section_table().section(index) else { break };
        if let Ok(Some((records, _))) = header.rel(endian, data) {
            let _ = rel.try_reserve_exact(records.len());
            for r in records {
                let r_info = info64(r.r_info(endian).into());
                if r_info as u32 != 0 {
                    rel.push(RelEntry { r_offset: r.r_offset(endian).into(), r_info });
                }
            }
        } else if let Ok(Some((records, _))) = header.rela(endian, data) {
            let _ = rela.try_reserve_exact(records.len());
            for r in records {
                let r_info = info64(r.r_info(endian, false).into());
                if r_info as u32 != 0 {
                    rela.push(RelaEntry {
                        r_offset: r.r_offset(endian).into(),
                        r_info,
                        r_addend: r.r_addend(endian).into(),
                    });
                }
            }
        }
    }
    rel.sort_unstable_by_key(|r| r.r_offset);
    rela.sort_unstable_by_key(|r| r.r_offset);
    (rel, rela)
}

// Store relocations in sorted vectors to avoid the per-entry overhead of a HashMap.
// amdgpu.ko has 17M relocations in .debug_info alone. DWARF reads resolve entries by offset.
impl<'a> SortedRelocationMap<'a> {
    pub(super) fn new(
        path: &'a Path,
        file: &'a File<'a>,
        section_name: &'static str,
        section_bases: &'a [Option<u64>],
    ) -> Self {
        let (rel, rela) = file.section_by_name(section_name).map(|section| match file {
            File::Elf32(elf) => collect_relocations(elf, section.index()),
            File::Elf64(elf) => collect_relocations(elf, section.index()),
            _ => Default::default(),
        }).unwrap_or_default();
        Self {
            rel,
            rela,
            file,
            section_bases,
            relocatable: file.kind() == ObjectKind::Relocatable,
            path,
            section_name,
            failed_resolutions: AtomicUsize::new(0),
        }
    }

    pub(super) fn relocate(&self, offset: u64, addend: u64) -> u64 {
        let (r_info, r_addend) = if let Ok(i) = self.rela.binary_search_by_key(&offset, |r| r.r_offset) {
            (self.rela[i].r_info, self.rela[i].r_addend)
        } else if let Ok(i) = self.rel.binary_search_by_key(&offset, |r| r.r_offset) {
            (self.rel[i].r_info, addend as i64)
        } else {
            return addend;
        };
        self.resolve_relocation(offset, r_info, r_addend).unwrap_or_else(|details| {
            dprintf!(2, "dwarf: bad relocation in {}({}) at {offset:#x}: {details}, r_info={r_info:#x}, addend={r_addend}",
                self.path.display(), self.section_name);
            self.failed_resolutions.fetch_add(1, Ordering::Relaxed);
            TOMBSTONE
        })
    }

    fn resolve_symbol_address(&self, symbol_index: SymbolIndex) -> Result<u64, String> {
        let symbol = self.file.symbol_by_index(symbol_index).map_err(|_| "Relocation with invalid symbol")?;
        let index = match symbol.section() {
            SymbolSection::Section(index) if self.relocatable => index,
            SymbolSection::Absolute | SymbolSection::Section(_) => return Ok(symbol.address()),
            SymbolSection::Undefined => return Err("Undefined relocation symbol".into()),
            _ => return Err("Unsupported symbol section".into()),
        };
        if let Some(base) = self.section_bases.get(index.0).copied().flatten() {
            return Ok(base.wrapping_add(symbol.address()));
        }
        let section = self.file.section_by_index(index).map_err(|_| "Invalid symbol section")?;
        let bytes = section.name_bytes().map_err(|err| format!("Cannot read name of section {}: {err}", index.0))?;
        let name = std::str::from_utf8(bytes)
            .map_err(|_| format!("Invalid name for section {}: {}", index.0, bytes.escape_ascii()))?;
        Err(format!("Missing base for section {name}"))
    }

    // Aim for parity with LLVM's DWARF reader for x86-64 and arm64 ELF.
    // DWARFContext.cpp uses llvm/lib/Object/RelocationResolver.cpp for these formulas.
    // S is the resolved symbol address, A the addend, and P the byte offset of the
    // relocated field within its DWARF section. lowN(x) takes the low N bits.
    //
    // x86-64                        arm64             Result
    // R_X86_64_NONE                 R_AARCH64_NONE    keep the field value (skipped during collection)
    // R_X86_64_64                   R_AARCH64_ABS64   S + A
    // R_X86_64_32, R_X86_64_32S     R_AARCH64_ABS32   low32(S + A)
    // R_X86_64_16                   R_AARCH64_ABS16   low16(S + A)
    // R_X86_64_8                                      low8(S + A)
    // R_X86_64_PC32, R_X86_64_PC64  R_AARCH64_PREL64  S + A - P
    //                               R_AARCH64_PREL32  low32(S + A - P)
    //                               R_AARCH64_PREL16  low16(S + A - P)
    //
    // LLVM also handles R_X86_64_DTPOFF32, R_X86_64_DTPOFF64 and
    // R_AARCH64_TLS_DTPREL64. These TLS relocations are still unsupported here.
    #[allow(non_snake_case)]
    fn resolve_relocation(&self, r_offset: u64, r_info: u64, r_addend: i64) -> Result<u64, String> {
        let symbol = (r_info >> 32) as usize;
        if symbol == 0 {
            return Err("Unsupported relocation target".into());
        }
        let r_type = r_info as u32;
        let (P, mask) = match r_type {
            elf::R_X86_64_64 | elf::R_AARCH64_ABS64 => (0, u64::MAX),
            elf::R_X86_64_32 | elf::R_X86_64_32S | elf::R_AARCH64_ABS32 => (0, u64::from(u32::MAX)),
            elf::R_X86_64_16 | elf::R_AARCH64_ABS16 => (0, u64::from(u16::MAX)),
            elf::R_X86_64_8 => (0, u64::from(u8::MAX)),
            elf::R_X86_64_PC32 | elf::R_X86_64_PC64 | elf::R_AARCH64_PREL64 => (r_offset, u64::MAX),
            elf::R_AARCH64_PREL32 => (r_offset, u64::from(u32::MAX)),
            elf::R_AARCH64_PREL16 => (r_offset, u64::from(u16::MAX)),
            _ => return Err(format!("Unsupported ELF relocation type {r_type}")),
        };
        let S = self.resolve_symbol_address(SymbolIndex(symbol))?;
        let A = r_addend as u64;
        Ok(S.wrapping_add(A).wrapping_sub(P) & mask)
    }
}

impl Drop for SortedRelocationMap<'_> {
    fn drop(&mut self) {
        let errors = self.failed_resolutions.load(Ordering::Relaxed);
        if errors > 0 {
            wprintf!("dwarf: {errors} errors resolving relocations for {}({})", self.path.display(), self.section_name);
        }
    }
}
