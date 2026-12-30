"""Built-in curated human and mouse consensus ligand-receptor signaling resources (zero network calls)."""
from __future__ import annotations

from itertools import product

# Canonical literature consensus human ligand-receptor pairs (incl. heteromeric multi-subunit complexes
# encoded with '_' as in CellChat / CellPhoneDB / LIANA+ / OmniPath). Zero external files or downloads.
_HUMAN_LR_PAIRS: tuple[tuple[str, str], ...] = (
    # TGF-beta / BMP / Activin / Nodal (heteromeric serine/threonine kinase receptors)
    ("TGFB1", "TGFBR1_TGFBR2"), ("TGFB2", "TGFBR1_TGFBR2"), ("TGFB3", "TGFBR1_TGFBR2"),
    ("TGFB1", "ACVR1B_TGFBR2"), ("TGFB1", "TGFBR1"), ("TGFB1", "TGFBR2"),
    ("BMP2", "BMPR1A_BMPR2"), ("BMP2", "BMPR1B_BMPR2"), ("BMP4", "BMPR1A_BMPR2"),
    ("BMP4", "BMPR1B_BMPR2"), ("BMP6", "BMPR1A_BMPR2"), ("BMP7", "ACVR1_BMPR2"),
    ("BMP7", "BMPR1A_BMPR2"), ("GDF15", "TGFBR2"), ("INHBA", "ACVR1B_ACVR2A"),
    ("INHBA", "ACVR1B_ACVR2B"), ("INHBB", "ACVR1B_ACVR2A"), ("NODAL", "ACVR1B_ACVR2B"),
    # Interferons & JAK/STAT Cytokines (heteromeric cytokine receptor complexes)
    ("IFNG", "IFNGR1_IFNGR2"), ("IFNA1", "IFNAR1_IFNAR2"), ("IFNB1", "IFNAR1_IFNAR2"),
    ("IFNL1", "IFNLR1_IL10RB"), ("IL2", "IL2RA_IL2RB_IL2RG"), ("IL2", "IL2RB_IL2RG"),
    ("IL4", "IL4R_IL2RG"), ("IL4", "IL4R_IL13RA1"), ("IL13", "IL4R_IL13RA1"),
    ("IL6", "IL6R_IL6ST"), ("LIF", "LIFR_IL6ST"), ("OSM", "OSMR_IL6ST"),
    ("OSM", "LIFR_IL6ST"), ("CNTF", "CNTFR_IL6ST"), ("IL11", "IL11RA_IL6ST"),
    ("IL7", "IL7R_IL2RG"), ("IL9", "IL9R_IL2RG"), ("IL15", "IL15RA_IL2RB_IL2RG"),
    ("IL15", "IL2RB_IL2RG"), ("IL21", "IL21R_IL2RG"), ("IL10", "IL10RA_IL10RB"),
    ("IL22", "IL22RA1_IL10RB"), ("IL12A", "IL12RB1_IL12RB2"), ("IL12B", "IL12RB1_IL12RB2"),
    ("IL23A", "IL12RB1_IL23R"), ("IL17A", "IL17RA_IL17RC"), ("IL17F", "IL17RA_IL17RC"),
    ("IL1A", "IL1R1_IL1RAP"), ("IL1B", "IL1R1_IL1RAP"), ("IL1B", "IL1R2"),
    ("IL18", "IL18R1_IL18RAP"), ("IL33", "IL1RL1_IL1RAP"), ("IL34", "CSF1R"),
    ("TSLP", "CRLF2_IL7R"), ("CSF1", "CSF1R"), ("CSF2", "CSF2RA_CSF2RB"),
    ("CSF3", "CSF3R"), ("EPO", "EPOR"), ("THPO", "MPL"), ("KITLG", "KIT"),
    ("FLT3LG", "FLT3"), ("MIF", "CD74_CXCR4"), ("MIF", "CD74_CD44"),
    ("MIF", "CD74_CXCR2"), ("MIF", "CD74"), ("MIF", "ACKR3"),
    # TNF Superfamily
    ("TNF", "TNFRSF1A"), ("TNF", "TNFRSF1B"), ("LTA", "TNFRSF1A"), ("LTA", "TNFRSF1B"),
    ("LTB", "LTBR"), ("LTA_LTB", "LTBR"), ("TNFSF10", "TNFRSF10A"), ("TNFSF10", "TNFRSF10B"),
    ("TNFSF11", "TNFRSF11A"), ("TNFSF12", "TNFRSF12A"), ("TNFSF13", "TNFRSF13B"),
    ("TNFSF13", "TNFRSF17"), ("TNFSF13B", "TNFRSF13B"), ("TNFSF13B", "TNFRSF13C"),
    ("TNFSF13B", "TNFRSF17"), ("TNFSF14", "TNFRSF14"), ("TNFSF14", "LTBR"),
    ("TNFSF15", "TNFRSF25"), ("TNFSF4", "TNFRSF4"), ("TNFSF9", "TNFRSF9"),
    ("CD40LG", "CD40"), ("CD70", "CD27"), ("FASLG", "FAS"), ("TNFSF18", "TNFRSF18"),
    # Chemokines (CXC, CC, CX3C, XC)
    ("CXCL1", "CXCR2"), ("CXCL2", "CXCR2"), ("CXCL3", "CXCR2"), ("CXCL5", "CXCR2"),
    ("CXCL6", "CXCR1"), ("CXCL6", "CXCR2"), ("CXCL8", "CXCR1"), ("CXCL8", "CXCR2"),
    ("CXCL9", "CXCR3"), ("CXCL10", "CXCR3"), ("CXCL11", "CXCR3"), ("CXCL11", "ACKR3"),
    ("CXCL12", "CXCR4"), ("CXCL12", "ACKR3"), ("CXCL13", "CXCR5"), ("CXCL14", "CXCR4"),
    ("CXCL16", "CXCR6"), ("PF4", "CXCR3"), ("PPBP", "CXCR2"),
    ("CCL2", "CCR2"), ("CCL2", "ACKR1"), ("CCL3", "CCR1"), ("CCL3", "CCR5"),
    ("CCL4", "CCR5"), ("CCL5", "CCR1"), ("CCL5", "CCR3"), ("CCL5", "CCR5"),
    ("CCL5", "ACKR1"), ("CCL7", "CCR1"), ("CCL7", "CCR2"), ("CCL8", "CCR2"),
    ("CCL8", "CCR5"), ("CCL11", "CCR3"), ("CCL13", "CCR2"), ("CCL17", "CCR4"),
    ("CCL18", "CCR8"), ("CCL19", "CCR7"), ("CCL20", "CCR6"), ("CCL21", "CCR7"),
    ("CCL22", "CCR4"), ("CCL25", "CCR9"), ("CCL27", "CCR10"), ("CCL28", "CCR10"),
    ("CX3CL1", "CX3CR1"), ("XCL1", "XCR1"), ("XCL2", "XCR1"),
    # Immune Checkpoints, Co-stimulation & Antigen Presentation
    ("CD274", "PDCD1"), ("PDCD1LG2", "PDCD1"), ("CD80", "CD28"), ("CD80", "CTLA4"),
    ("CD86", "CD28"), ("CD86", "CTLA4"), ("ICOSLG", "ICOS"), ("LGALS9", "HAVCR2"),
    ("LGALS9", "CD44"), ("LGALS9", "PTPRC"), ("PVR", "TIGIT"), ("PVR", "CD226"),
    ("PVR", "CD96"), ("NECTIN2", "TIGIT"), ("NECTIN2", "CD226"), ("CD47", "SIRPA"),
    ("CD200", "CD200R1"), ("CD52", "SIGLEC10"), ("CD24", "SIGLEC10"), ("BTLA", "TNFRSF14"),
    ("HLA-A", "CD8A"), ("HLA-A", "CD8B"), ("HLA-B", "CD8A"), ("HLA-C", "CD8A"),
    ("HLA-E", "KLRC1_KLRD1"), ("HLA-E", "KLRC2_KLRD1"), ("HLA-E", "CD8A"),
    ("HLA-DRA", "CD4"), ("HLA-DRB1", "CD4"), ("HLA-DPA1", "CD4"), ("HLA-DPB1", "CD4"),
    ("HLA-DQA1", "CD4"), ("HLA-DQB1", "CD4"), ("HLA-DRA", "LAG3"), ("FGL1", "LAG3"),
    ("B2M", "LILRB1"), ("HLA-G", "LILRB1"), ("HLA-G", "LILRB2"),
    ("ICAM1", "ITGAL_ITGB2"), ("ICAM1", "ITGAM_ITGB2"), ("ICAM1", "SPN"),
    ("ICAM2", "ITGAL_ITGB2"), ("VCAM1", "ITGA4_ITGB1"), ("VCAM1", "ITGA4_ITGB7"),
    ("MADCAM1", "ITGA4_ITGB7"), ("SELPLG", "SELP"), ("SELPLG", "SELL"), ("CD2", "CD58"),
    ("CLEC2B", "KLRB1"), ("CLEC2D", "KLRB1"), ("MICA", "KLRK1"), ("MICB", "KLRK1"),
    ("ULBP1", "KLRK1"), ("ULBP2", "KLRK1"), ("NCR3LG1", "NCR3"),
    # VEGF / PDGF / FGF / EGF / HGF / IGF / NGF / Angiopoietin Growth Factors
    ("VEGFA", "FLT1"), ("VEGFA", "KDR"), ("VEGFA", "FLT1_KDR"), ("VEGFA", "NRP1"),
    ("VEGFB", "FLT1"), ("VEGFC", "FLT4"), ("VEGFC", "KDR"), ("VEGFD", "FLT4"),
    ("PGF", "FLT1"), ("ANGPT1", "TEK"), ("ANGPT2", "TEK"), ("ANGPT2", "ITGA5_ITGB1"),
    ("PDGFA", "PDGFRA"), ("PDGFB", "PDGFRB"), ("PDGFB", "PDGFRA"), ("PDGFC", "PDGFRA"),
    ("PDGFD", "PDGFRB"), ("EGF", "EGFR"), ("TGFA", "EGFR"), ("AREG", "EGFR"),
    ("EREG", "EGFR"), ("EREG", "ERBB4"), ("HBEGF", "EGFR"), ("HBEGF", "ERBB4"),
    ("BTC", "EGFR"), ("BTC", "ERBB4"), ("NRG1", "ERBB3"), ("NRG1", "ERBB4"),
    ("NRG1", "ERBB2_ERBB3"), ("NRG2", "ERBB3"), ("NRG3", "ERBB4"),
    ("FGF1", "FGFR1"), ("FGF1", "FGFR2"), ("FGF2", "FGFR1"), ("FGF2", "FGFR2"),
    ("FGF2", "FGFR3"), ("FGF7", "FGFR2"), ("FGF9", "FGFR2"), ("FGF9", "FGFR3"),
    ("FGF10", "FGFR2"), ("FGF18", "FGFR3"), ("FGF19", "FGFR4"), ("FGF21", "FGFR1_KLB"),
    ("HGF", "MET"), ("MST1", "MST1R"), ("IGF1", "IGF1R"), ("IGF2", "IGF1R"),
    ("IGF2", "IGF2R"), ("INS", "INSR"), ("NGF", "NTRK1"), ("NGF", "NGFR"),
    ("BDNF", "NTRK2"), ("NTF3", "NTRK3"), ("GDNF", "GFRA1_RET"), ("MDK", "NCL"),
    ("MDK", "LRP1"), ("MDK", "SDC1"), ("MDK", "SDC2"), ("MDK", "SDC4"),
    ("MDK", "ITGA4_ITGB1"), ("MDK", "ITGA6_ITGB1"), ("PTN", "PTPRZ1"), ("PTN", "NCL"),
    ("PTN", "SDC2"), ("PTN", "SDC3"), ("PTN", "ALK"), ("NAMPT", "INSR"), ("NAMPT", "ITGA5_ITGB1"),
    # Notch, Wnt, Hedgehog & Hippo / Developmental Pathways
    ("DLL1", "NOTCH1"), ("DLL1", "NOTCH2"), ("DLL3", "NOTCH1"), ("DLL4", "NOTCH1"),
    ("DLL4", "NOTCH4"), ("JAG1", "NOTCH1"), ("JAG1", "NOTCH2"), ("JAG1", "NOTCH3"),
    ("JAG2", "NOTCH1"), ("JAG2", "NOTCH2"), ("DLK1", "NOTCH1"),
    ("WNT2", "FZD1_LRP6"), ("WNT2B", "FZD4_LRP5"), ("WNT3", "FZD1_LRP6"),
    ("WNT3A", "FZD1_LRP6"), ("WNT3A", "FZD7_LRP6"), ("WNT4", "FZD6_LRP6"),
    ("WNT5A", "FZD2"), ("WNT5A", "FZD5"), ("WNT5A", "ROR1"), ("WNT5A", "ROR2"),
    ("WNT5A", "MCAM"), ("WNT5B", "FZD3"), ("WNT7A", "FZD5_LRP6"), ("WNT7B", "FZD4_LRP5"),
    ("WNT10B", "FZD1_LRP6"), ("WNT11", "FZD7"), ("RSPO1", "LGR4"), ("RSPO1", "LGR5"),
    ("RSPO2", "LGR4"), ("RSPO3", "LGR4"), ("RSPO3", "LGR5"), ("RSPO3", "LGR6"),
    ("SHH", "PTCH1"), ("IHH", "PTCH1"), ("DHH", "PTCH1"),
    # ECM, Integrins, Adhesion & TME Remodeling (heteromeric alpha/beta integrins)
    ("SPP1", "CD44"), ("SPP1", "ITGAV_ITGB1"), ("SPP1", "ITGAV_ITGB3"),
    ("SPP1", "ITGAV_ITGB5"), ("SPP1", "ITGA4_ITGB1"), ("SPP1", "ITGA5_ITGB1"),
    ("FN1", "ITGA4_ITGB1"), ("FN1", "ITGA5_ITGB1"), ("FN1", "ITGAV_ITGB1"),
    ("FN1", "ITGAV_ITGB3"), ("FN1", "CD44"), ("FN1", "SDC4"),
    ("COL1A1", "ITGA1_ITGB1"), ("COL1A1", "ITGA2_ITGB1"), ("COL1A1", "DDR1"),
    ("COL1A1", "DDR2"), ("COL1A1", "CD44"), ("COL1A1", "SDC1"), ("COL1A1", "SDC4"),
    ("COL1A2", "ITGA1_ITGB1"), ("COL1A2", "ITGA2_ITGB1"), ("COL1A2", "CD44"),
    ("COL3A1", "ITGA1_ITGB1"), ("COL3A1", "DDR1"), ("COL3A1", "DDR2"),
    ("COL4A1", "ITGA1_ITGB1"), ("COL4A1", "ITGA2_ITGB1"), ("COL4A1", "CD44"),
    ("COL4A2", "ITGA1_ITGB1"), ("COL6A1", "ITGA1_ITGB1"), ("COL6A2", "ITGA1_ITGB1"),
    ("COL6A3", "ITGA1_ITGB1"), ("COL6A3", "CD44"),
    ("LAMA1", "ITGA6_ITGB1"), ("LAMA2", "ITGA6_ITGB1"), ("LAMA3", "ITGA3_ITGB1"),
    ("LAMA3", "ITGA6_ITGB4"), ("LAMA4", "ITGA6_ITGB1"), ("LAMA5", "ITGA3_ITGB1"),
    ("LAMA5", "ITGA6_ITGB1"), ("LAMB1", "ITGA6_ITGB1"), ("LAMB2", "ITGA6_ITGB1"),
    ("LAMC1", "ITGA6_ITGB1"), ("LAMC1", "CD44"), ("LAMC2", "ITGA6_ITGB4"),
    ("THBS1", "CD47"), ("THBS1", "CD36"), ("THBS1", "SDC1"), ("THBS1", "SDC4"),
    ("THBS1", "ITGA3_ITGB1"), ("THBS1", "ITGAV_ITGB3"), ("THBS2", "CD47"), ("THBS2", "CD36"),
    ("TNC", "ITGAV_ITGB1"), ("TNC", "ITGAV_ITGB3"), ("TNC", "SDC4"), ("TNC", "TLR4"),
    ("POSTN", "ITGAV_ITGB3"), ("POSTN", "ITGAV_ITGB5"), ("VTN", "ITGAV_ITGB3"),
    ("VTN", "ITGAV_ITGB5"), ("FGB", "ITGAM_ITGB2"), ("VIM", "CD44"),
    ("CDH1", "CDH1"), ("CDH1", "ITGAE_ITGB7"), ("CDH2", "CDH2"), ("CDH5", "CDH5"),
    ("PECAM1", "PECAM1"), ("ESAM", "ESAM"), ("OCLN", "OCLN"), ("CLDN1", "CLDN1"),
    ("JAM2", "JAM3"), ("JAM2", "ITGA4_ITGB1"), ("APP", "CD74"), ("APP", "SORL1"),
    # Ephrin, Semaphorin, Slit/Robo & Axon Guidance
    ("EFNA1", "EPHA2"), ("EFNA1", "EPHA4"), ("EFNA5", "EPHA2"), ("EFNA5", "EPHA4"),
    ("EFNB1", "EPHB1"), ("EFNB1", "EPHB2"), ("EFNB2", "EPHB2"), ("EFNB2", "EPHB4"),
    ("EFNB3", "EPHB2"), ("SEMA3A", "PLXNA1_NRP1"), ("SEMA3A", "NRP1"),
    ("SEMA3C", "PLXND1_NRP1"), ("SEMA3E", "PLXND1"), ("SEMA4A", "PLXNB1"),
    ("SEMA4D", "PLXNB1"), ("SEMA4D", "PLXNB2"), ("SEMA4D", "CD72"),
    ("SEMA5A", "PLXNA1"), ("SEMA6A", "PLXNA2"), ("SEMA7A", "ITGA1_ITGB1"),
    ("SLIT2", "ROBO1"), ("SLIT2", "ROBO2"), ("SLIT3", "ROBO1"), ("NTN1", "UNC5B"),
    ("NTN1", "DCC"), ("NRXN1", "NLGN1"), ("NRXN1", "NLGN2"), ("NRXN3", "NLGN1"),
    # Myeloid, Complement, Lipid, Metabolic & Neuropeptide Signaling
    ("APOE", "TREM2"), ("APOE", "LRP1"), ("APOE", "LDLR"), ("APOE", "SORL1"),
    ("GAS6", "AXL"), ("GAS6", "MERTK"), ("GAS6", "TYRO3"), ("PROS1", "AXL"),
    ("PROS1", "MERTK"), ("PROS1", "TYRO3"), ("C3", "C3AR1"), ("C3", "ITGAM_ITGB2"),
    ("C3", "ITGAX_ITGB2"), ("C3", "CR2"), ("C5", "C5AR1"), ("ANXA1", "FPR1"),
    ("ANXA1", "FPR2"), ("SAA1", "FPR2"), ("HMGB1", "AGER"), ("HMGB1", "TLR4"),
    ("S100A8", "TLR4"), ("S100A9", "TLR4"), ("S100A9", "AGER"), ("LGALS3", "MERTK"),
    ("GRN", "SORT1"), ("GRN", "TNFRSF1A"), ("PSAP", "GPR37"), ("PSAP", "GPR37L1"),
    ("ADM", "CALCRL"), ("EDN1", "EDNRA"), ("EDN1", "EDNRB"), ("EDN2", "EDNRA"),
    ("EDN3", "EDNRB"), ("AGT", "AGTR1"), ("APLN", "APLNR"), ("ADIPOQ", "ADIPOR1"),
    ("ADIPOQ", "ADIPOR2"), ("LEP", "LEPR"), ("RETN", "CAP1"), ("RETN", "TLR4"),
    ("RARRES2", "CMKLR1"), ("SERPINA1", "LRP1"), ("TIMP1", "CD63"), ("PLAU", "PLAUR"),
    ("GDF11", "ACVR1B_ACVR2A"), ("BST2", "LILRA4"), ("CD99", "CD99"), ("CD99", "PILRA"),
    ("COPA", "CD74"), ("CLEC11A", "ITGA11_ITGB1"), ("CCN2", "LRP1"), ("CCN2", "ITGAV_ITGB3"),
    ("SPP1", "ITGA9_ITGB1"), ("VEGFA", "NRP2"), ("IL1RN", "IL1R1"), ("CXCL12", "DPP4"),
    ("VIP", "VIPR1"), ("VIP", "VIPR2"), ("SST", "SSTR1"), ("SST", "SSTR2"),
    ("NPY", "NPY1R"), ("NPY", "NPY2R"), ("TAC1", "TACR1"), ("PENK", "OPRM1"),
    ("PDYN", "OPRK1"), ("CCK", "CCKBR"), ("CRH", "CRHR1"), ("OXT", "OXTR"),
    ("AVP", "AVPR1A"), ("GHRH", "GHRHR"), ("NPPA", "NPR1"), ("NPPB", "NPR1"),
)

# Mouse orthologs (MGI symbols) of the human genes above that are not simply written the same way: all others are (Tgfb1 for TGFB1). Where mice have no such gene there is none, and
# where they have several that do the same (insulin, interferon lambda) all are listed; of longer lists of recent copies, the one that is usually meant.
_MOUSE_ORTHOLOGS: dict[str, tuple[str, ...]] = {
    "AGTR1": ("Agtr1a",), "C5": ("Hc",), "CCL21": ("Ccl21a",), "CCL27": ("Ccl27a",), "CD24": ("Cd24a",), "CD8B": ("Cd8b1",), "CXCL6": ("Cxcl5",), "FASLG": ("Fasl",),
    "FGF19": ("Fgf15",), "FLT3LG": ("Flt3l",), "ICOSLG": ("Icosl",), "IFNL1": ("Ifnl2", "Ifnl3"), "IL11RA": ("Il11ra1",), "IL4R": ("Il4ra",), "IL6R": ("Il6ra",),
    "INS": ("Ins1", "Ins2"), "KITLG": ("Kitl",), "KLRB1": ("Klrb1b",), "LILRB1": ("Pirb",), "SERPINA1": ("Serpina1a",), "SIGLEC10": ("Siglecg",), "TNFRSF10A": ("Tnfrsf10b",),
    "HLA-A": ("H2-K1",), "HLA-B": ("H2-D1",), "HLA-E": ("H2-T23",), "HLA-DQA1": ("H2-Aa",), "HLA-DQB1": ("H2-Ab1",), "HLA-DRA": ("H2-Ea",), "HLA-DRB1": ("H2-Eb1",),
    **dict.fromkeys((
        "CCL13", "CCL18", "CD58", "CLEC2B", "CXCL8", "HLA-C", "HLA-DPA1", "HLA-DPB1", "HLA-G", "LILRA4", "LILRB2", "MICA", "MICB", "NCR3", "NCR3LG1", "ULBP2", "XCL2",
    ), ()),
}


def _to_mouse(entity: str) -> list[str]:
    """The mouse genes, or complexes of them, that stand for a human one."""
    parts = [_MOUSE_ORTHOLOGS.get(gene, (gene[:1] + gene[1:].lower(),)) for gene in entity.split("_")]
    return ["_".join(genes) for genes in product(*parts)]


def get_lr_resource(resource: str) -> list[tuple[str, str]]:
    """Return built-in consensus ligand-receptor pairs for 'human' or 'mouse' (zero network calls)."""
    key = str(resource).strip().lower()
    if key in ("human", "hsapiens", "homo_sapiens", "consensus", "consensus_human"):
        return list(_HUMAN_LR_PAIRS)
    if key in ("mouse", "mmusculus", "mus_musculus", "consensus_mouse"):
        return list(dict.fromkeys(pair for ligand, receptor in _HUMAN_LR_PAIRS for pair in product(_to_mouse(ligand), _to_mouse(receptor))))
    raise ValueError(f"Unknown built-in L-R resource {resource!r}. Supported: 'human', 'mouse'.")
