use std::path::Path;
use object::elf;
use object::read::elf::{CrelIterator, ElfFile, FileHeader, SectionHeader};
use object::{
    File,
    Object, ObjectKind, ObjectSection, ObjectSymbol,
    Relocation, RelocationFlags, RelocationKind, RelocationTarget,
    Section, SectionIndex, SymbolIndex, SymbolSection,
};

const TOMBSTONE: u64 = u64::MAX - 1;

#[derive(Debug, Default)]
pub(super) struct SortedRelocationMap {
    rel: Vec<RelEntry>,
    rela: Vec<RelaEntry>,
    tombstones: Vec<u64>,
}

#[derive(Debug)]
struct RelEntry {
    offset: u64,
    value: u64,
    mask: u64,
}

#[derive(Debug)]
struct RelaEntry {
    offset: u64,
    value: u64,
}

fn elf_relocation_count<Elf: FileHeader>(file: &ElfFile<'_, Elf>, mut index: SectionIndex) -> Option<(usize, usize)> {
    let endian = file.endian();
    let mut rel_count = 0usize;
    let mut rela_count = 0usize;
    while let Some(next) = file.elf_relocation_sections().get(index) {
        let header = file.elf_section_table().section(next).ok()?;
        let data = header.data(endian, file.data()).ok()?;
        match header.sh_type(endian) {
            elf::SHT_REL => rel_count = rel_count.checked_add(data.len() / size_of::<Elf::Rel>())?,
            elf::SHT_RELA => rela_count = rela_count.checked_add(data.len() / size_of::<Elf::Rela>())?,
            elf::SHT_CREL => {
                let records = CrelIterator::new(data).ok()?;
                let entries = records.len().min(data.len());
                if records.is_rela() {
                    rela_count = rela_count.checked_add(entries)?;
                } else {
                    rel_count = rel_count.checked_add(entries)?;
                }
            }
            _ => return None,
        }
        index = next;
    }
    Some((rel_count, rela_count))
}

// A vector backed implementation of `object::read::RelocationMap`
// for DWARF loading.
//
// Adapted from version 0.39.1 of `object` crate from Gimli project
// (https://github.com/gimli-rs/object). Original code is under MIT
// license:
//
//   Copyright (c) 2015 The Gimli Developers
//
//   Permission is hereby granted, free of charge, to any
//   person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the
//   Software without restriction, including without
//   limitation the rights to use, copy, modify, merge,
//   publish, distribute, sublicense, and/or sell copies of
//   the Software, and to permit persons to whom the Software
//   is furnished to do so, subject to the following
//   conditions:
//
//   The above copyright notice and this permission notice
//   shall be included in all copies or substantial portions
//   of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
//   ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
//   TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
//   SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//   CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
//   OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
//   IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//   DEALINGS IN THE SOFTWARE.
//
// This version replaces backing storage for relocation records.
// Original version uses a HashMap, this version uses sorted vectors.
// The representation change reduces load time of the amdgpu.ko
// Linux kernel module from ~5 seconds to ~0.5 seconds,
// the relocation table size is reduced from ~800Mb to ~270Mb.
// The amdgpu.ko module contains 17M relocation records
// in .debug_info section.
impl SortedRelocationMap {
    pub(super) fn new<'data>(
        path: &Path,
        file: &File<'data>,
        section: &Section<'data, '_>,
        section_bases: &[Option<u64>],
    ) -> Self {
        let count = match file {
            File::Elf32(elf) => elf_relocation_count(elf, section.index()),
            File::Elf64(elf) => elf_relocation_count(elf, section.index()),
            _ => None,
        };
        let relocatable = file.kind() == ObjectKind::Relocatable;
        let resolve_symbol_address = |symbol_index: SymbolIndex| -> Result<u64, String> {
            let symbol = file.symbol_by_index(symbol_index).map_err(|_| "Relocation with invalid symbol")?;
            let index = match symbol.section() {
                SymbolSection::Section(index) if relocatable => index,
                SymbolSection::Absolute | SymbolSection::Section(_) => return Ok(symbol.address()),
                SymbolSection::Undefined => return Err("Undefined relocation symbol".into()),
                _ => return Err("Unsupported symbol section".into()),
            };
            if let Some(base) = section_bases.get(index.0).copied().flatten() {
                return Ok(base.wrapping_add(symbol.address()));
            }
            let section = file.section_by_index(index).map_err(|_| "Invalid symbol section")?;
            let bytes = section.name_bytes().map_err(|err| format!("Cannot read name of section {}: {err}", index.0))?;
            let name = std::str::from_utf8(bytes)
                .map_err(|_| format!("Invalid name for section {}: {}", index.0, bytes.escape_ascii()))?;
            Err(format!("Missing base for section {name}"))
        };
        let mut relocs = Self::default();
        // R_*_NONE records need no entry. If the reservation fails, grow on demand.
        let (rel_count, rela_count) = count.unwrap_or_default();
        let _ = relocs.rel.try_reserve_exact(rel_count);
        let _ = relocs.rela.try_reserve_exact(rela_count);
        for (offset, relocation) in section.relocations() {
            if relocation.kind() == RelocationKind::None {
                continue;
            }
            let (value, mask) = match resolve_relocation(&resolve_symbol_address, &relocation, offset) {
                Ok(result) => result,
                Err(details) => {
                    dprintf!(
                        2,
                        "dwarf: bad relocation in file {} at offset {offset:#x}: {details}, {relocation:?}",
                        path.display()
                    );
                    relocs.tombstones.push(offset);
                    continue;
                }
            };
            if relocation.has_implicit_addend() {
                relocs.rel.push(RelEntry { offset, value, mask });
            } else {
                relocs.rela.push(RelaEntry { offset, value: value & mask });
            }
        }
        relocs.rel.sort_unstable_by_key(|entry| entry.offset);
        relocs.rela.sort_unstable_by_key(|entry| entry.offset);
        relocs.tombstones.sort_unstable();
        let num_bad_relocs = relocs.tombstones.len();
        if num_bad_relocs > 0 {
            wprintf!(
                "dwarf: {num_bad_relocs} errors while collecting relocations for {}",
                path.display()
            );
        }
        relocs
    }

    pub(super) fn relocate(&self, offset: u64, addend: u64) -> u64 {
        if let Ok(i) = self.rela.binary_search_by_key(&offset, |entry| entry.offset) {
            return self.rela[i].value;
        }
        if let Ok(i) = self.rel.binary_search_by_key(&offset, |entry| entry.offset) {
            let entry = &self.rel[i];
            return addend.wrapping_add(entry.value) & entry.mask;
        }
        if self.tombstones.binary_search(&offset).is_ok() {
            return TOMBSTONE;
        }
        addend
    }
}

// Aim for parity with LLVM's DWARF reader for x86-64 and arm64 ELF.
// DWARFContext.cpp uses llvm/lib/Object/RelocationResolver.cpp for these formulas.
// S is the resolved symbol address, A the addend, and P the byte offset of the
// relocated field within its DWARF section. lowN(x) takes the low N bits.
//
// x86-64                        arm64             Result
// R_X86_64_NONE                 R_AARCH64_NONE    keep the field value (handled by the caller)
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
fn resolve_relocation(
    resolve_symbol_address: impl Fn(SymbolIndex) -> Result<u64, String>,
    relocation: &Relocation,
    offset: u64,
) -> Result<(u64, u64), String> {
    let RelocationTarget::Symbol(index) = relocation.target() else {
        return Err("Unsupported relocation target".into());
    };
    let RelocationFlags::Elf { r_type } = relocation.flags() else {
        return Err("Unsupported relocation type".into());
    };
    let (P, mask) = match r_type {
        elf::R_X86_64_64 | elf::R_AARCH64_ABS64 => (0, u64::MAX),
        elf::R_X86_64_32 | elf::R_X86_64_32S | elf::R_AARCH64_ABS32 => (0, u64::from(u32::MAX)),
        elf::R_X86_64_16 | elf::R_AARCH64_ABS16 => (0, u64::from(u16::MAX)),
        elf::R_X86_64_8 => (0, u64::from(u8::MAX)),
        elf::R_X86_64_PC32 | elf::R_X86_64_PC64 | elf::R_AARCH64_PREL64 => (offset, u64::MAX),
        elf::R_AARCH64_PREL32 => (offset, u64::from(u32::MAX)),
        elf::R_AARCH64_PREL16 => (offset, u64::from(u16::MAX)),
        _ => return Err(format!("Unsupported ELF relocation type {r_type}")),
    };
    let S = resolve_symbol_address(index)?;
    let A = relocation.addend() as u64;
    Ok((S.wrapping_add(A).wrapping_sub(P), mask))
}
