"""Real ClinicalTrials.gov lines from the hand-labelled sample (data/labeling), with the expected outcome.

Lines I labelled 'wrong' or 'partial' must now ABSTAIN (or parse correctly), and lines labelled 'correct'
must still parse the same way. Expected values come from the labels, not from whatever the code outputs.
"""
import pytest

from oncomatch.extract import Extractor
from oncomatch.realdata import analyse_line

A = None  # abstain

CASES = [
    # --- labelled correct: must keep parsing ---
    ("inclusion", "ECOG performance status 0 or 1", ("ecog", "between", (0.0, 1.0), "")),
    ("inclusion", "≥ 18 years of age.", ("age", ">=", (18.0,), "")),
    ("inclusion", "Eastern Cooperative Oncology Group performance status 0-1", ("ecog", "between", (0.0, 1.0), "")),
    ("inclusion", "ECOG Performance Status ≤ 2", ("ecog", "<=", (2.0,), "")),
    ("inclusion", "Genetic testing indicates a BRAF V600E mutation;", ("biomarker", "has", ("V600E",), "BRAF")),
    ("exclusion", "Symptomatic, untreated, or actively progressing CNS metastases", ("brain_mets", "has", (True,), "")),
    ("inclusion", "Diagnosed with NSCLC through histology or cytology;", ("cancer", "==", ("NSCLC",), "")),
    ("inclusion", "Advanced or metastatic stage IV.", ("stage", "==", (4.0,), "")),
    ("inclusion", "At least 18 years old and has provided informed consent.", ("age", ">=", (18.0,), "")),
    ("inclusion", "Age ≥18 years at signing informed consent form (ICF).", ("age", ">=", (18.0,), "")),
    # --- labelled wrong/partial: must abstain ---
    ("exclusion", "Adverse events from prior anti-cancer therapy that have not resolved to Grade ≤1 or better, with the exception of alopecia of any grade and Grade ≤2 peripheral neuropathy", A),
    ("inclusion", "Confirmed EGFR atypical mutation.", A),
    ("exclusion", "Discovery of a cancerous pathology (other than breast cancer for patients) during participant follow-up. For healthy volunteers:", A),
    ("exclusion", "For participants with melanoma: lactate dehydrogenase (LDH) >2×ULN.", A),
    ("inclusion", "Systemic therapy within at least 2 weeks or 3 half-lives, whichever is shorter, prior to enrollment.", A),
    ("inclusion", "Documented HER2-negative tumor according to ASCO/CAP guidelines", A),
    ("inclusion", "History of ≥1 non-melanoma skin cancer (NMSC) diagnosed within the last 5 years", A),
    ("exclusion", "Patients who have not recovered to ≤ Grade 1 (CTCAE v5.0) from toxicities caused by prior chemotherapy, radiotherapy, and other anti-tumor therapies, including immunotherapy", A),
    ("inclusion", "No prior ALK TKI treatment for advanced (Stage IIIB/C not amenable for multimodality treatment) or metastatic (Stage IV) disease (e.g., alectinib, brigatinib).", A),
    ("inclusion", "Creatinine clearance ≥50 mL/min (calculated by Cockcroft-Gault formula);", A),
    ("exclusion", "Absence of target KRAS mutations (G12/G13) in the primary tumor.", A),
    ("inclusion", "Part 2: Patients with BRAF mutation positive tumors and HCC", A),
    ("exclusion", "Patients with CSF dissemination only without any parenchymal brain metastases", A),
    ("exclusion", "Phase II Cohort 1 (NSCLC):Exclude subjects with known EGFR, ALK, ROS1, BRAF, MET, RET, or RAS mutations; exclude mixed NSCLC/SCLC histology.", A),
    ("inclusion", "In case of 1-4 brain metastases:", A),
    ("inclusion", "\\[PDAC Expansion Cohort(s)\\] Participant has a documented KRAS G12V, G12D, G12C, G12R, G12A or G13D mutation determined by local testing.", A),
    ("exclusion", "Metastatic (Stage IV) breast cancer or clinical node stage 3 (cN3) nodal involvement", A),
    ("inclusion", "ALT and AST ≤2.5 × ULN (≤5 × ULN in case of liver metastases);", A),
    ("inclusion", "Subjects with unresectable or metastatic melanoma (Stage III/IV) confirmed by histology or cytology", A),
    ("inclusion", "Histologically confirmed diagnosis of adenocarcinoma of the colon or rectum with either a KRAS G12C or KRAS G12S mutation.", A),
    ("inclusion", "Patients who have received at least 2-4 months of TKI therapy without progression", A),
    ("inclusion", "Confirmed presence of EGFR PACC mutations by genetic testing at a tertiary Grade A hospital.", A),
    ("exclusion", "Active HBV (HBsAg+ with HBV DNA >200IU/mL or >1000 copies/mL), active HCV, known HIV/AIDS", A),
    ("inclusion", "Subject has advanced solid cancer, defined as unresectable, advanced, and/or metastatic disease (Stage III or IV) after at least 1 line of approved systemic standard of care (SOC) treatment regimen", A),
    ("exclusion", "contralateral breast cancer", A),
    ("inclusion", "At least one brain metastasis must be of ≥5 mm in diameter", A),
    ("exclusion", "Diagnosed with other malignant diseases outside of colorectal cancer within 5 years prior to the first dose (excluding surgically cured basal cell carcinoma)", A),
    ("inclusion", "Serum creatinine ≤ 1.5 × upper limit of normal (ULN)", A),
    ("exclusion", "Active, uncontrolled infections", A),
    ("inclusion", "\\[Other Solid Tumor Expansion Cohort\\] Participant has a documented KRAS G12V, G12D, G12C, G12R, G12A or G13D mutation or KRAS amplification (copy number \\>/=4) determined by local testing.", A),
    ("exclusion", "Another non-cured cancer in the last 2 years, except for in situ carcinoma of the cervix, breast, prostate", A),
    ("inclusion", "Participants with previously treated brain metastases are eligible to participate if:", A),
    ("exclusion", "Active brain metastasis or carcinomatous meningitis. If participants have had brain metastases resected or have received radiation therapy, they may be eligible if: (1) study treatment begins at least 4 weeks from the end of brain-specific therapy", A),
    # --- labelled missed or boundary: allowed to improve ---
    ("exclusion", "Age < 19 years", ("age", "<", (19.0,), "")),
    ("exclusion", "Individuals under the age of 18 years", ("age", "<", (18.0,), "")),
    # round 3: "for metastatic breast cancer" is a treatment setting we cannot model, so this now abstains (was a parse)
    ("exclusion", "Received more than two chemotherapy regimens for metastatic breast cancer;", A),
]


@pytest.fixture(scope="module")
def ex():
    return Extractor()


@pytest.mark.parametrize("kind,line,expected", CASES, ids=[f"{i}" for i in range(len(CASES))])
def test_real_line(ex, kind, line, expected):
    c = analyse_line(ex, kind, line)["criterion"]
    got = None if c is None else (c.field, c.op, c.value, c.name)
    assert got == expected, f"{line[:70]!r} -> {got}"


def test_giant_paragraph_abstains(ex):
    assert analyse_line(ex, "inclusion", "At least 1 prior line of therapy. " * 20)["criterion"] is None


# --- leftovers found after the first re-check of the 120 dev lines ---
def test_gene_without_variant_abstains(ex):
    line = "Evidence of an eligible PIK3CA mutation based on pre-existing test results from blood or tumor tissue."
    assert analyse_line(ex, "inclusion", line)["criterion"] is None


def test_exception_sentence_stays_with_its_condition():
    from oncomatch.realdata import split_sentences
    line = "Active brain metastasis or carcinomatous meningitis. If participants have had brain metastases resected, they may be eligible if: (1) at least 4 weeks"
    assert len(split_sentences(line)) == 1


def test_normal_sentences_still_split():
    from oncomatch.realdata import split_sentences
    assert len(split_sentences("ECOG performance status 0 or 1. Patients must have adequate organ function")) == 2


# --- the 10 'wrong' parses found on the FIRST fresh sample (round 2): all must now abstain ---
FRESH_WRONG = [
    ("inclusion", "Treatment naive or have received prior standard therapy appropriate for tumor type and stage"),
    ("exclusion", "Prior ≥Grade 3 immune-mediated adverse events (imAEs) or permanent discontinuation due to imAEs during anti-PD-(L)1 therapy."),
    ("inclusion", "Patients must have the prespecified a central laboratory or previous test report confirming the presence of a specific FGFR2/3 mutation, fusion, or overexpression in tumor tissue or blood based on central laboratory test or previous test reports."),
    ("exclusion", "No more than three line of previous systemic chemotherapy, excluding neo-adjuvant and adjuvant chemotherapy. (No limitation on hormone therapy"),
    ("inclusion", "For patients enrolled in the pharmacokinetic study: no prior treatment with furmonertinib (either in combination or as monotherapy)"),
    ("inclusion", "Pancreatic or breast cancer, as described below."),
    ("inclusion", "Failure of prior osimertinib or other third-generation EGFR-TKI therapy as first-line therapy (regardless of EGFR T790M mutation status);"),
    ("exclusion", "Prior treatment with KRAS G12C inhibitors or pan-KRAS/RAS inhibitors"),
    ("exclusion", "Presence of symptomatic or severe valvular heart disease (severe by local echo graphic criteria or American Heart Association/American Cardiac College Stage C or D). iv"),
    ("inclusion", "tyrosine kinase inhibitors [TKIs] targeting HER2 mutations, except for pan-HER class TKIs."),
]


@pytest.mark.parametrize("kind,line", FRESH_WRONG, ids=[str(i) for i in range(len(FRESH_WRONG))])
def test_fresh_wrong_now_abstains(ex, kind, line):
    assert analyse_line(ex, kind, line)["criterion"] is None


@pytest.mark.parametrize("kind,line,expected", [
    ("inclusion", "Previous chemotherapy for the advanced stage is ≤ 2 lines.", ("prior_lines", "<=", (2.0,), "")),
    ("inclusion", "Subjects must have received ≤3 prior lines of therapy", ("prior_lines", "<=", (3.0,), "")),
    ("inclusion", "Cutaneous, mucosal or uveal melanoma are permitted.", ("cancer", "==", ("melanoma",), "")),
    ("inclusion", "Patients with non-small cell lung cancer (NSCLC) confirmed by histopathological examination", ("cancer", "==", ("NSCLC",), "")),
    ("inclusion", "Stage IV (based on AJCC staging guidelines) at the time of enrollment.", ("stage", "==", (4.0,), "")),
    ("inclusion", "Documented any known activating HER2 mutation.", ("biomarker", "has", (), "HER2")),
])
def test_fresh_correct_still_parse(ex, kind, line, expected):
    c = analyse_line(ex, kind, line)["criterion"]
    assert c is not None and (c.field, c.op, c.value, c.name) == expected


# --- round 3: the 3 wrong + 11 partial parses found on the second fresh sample must now abstain or parse fully ---
FRESH2_ABSTAIN = [
    ("exclusion", "Gliomas harbouring a BRAF V600E mutation in paediatric (1 to \\<16 years) or TYA (16 to \\<18 years) patients"),
    ("inclusion", "METex14 skipping mutation who had received 3 or more lines prior systemic therapies without MET inhibitor for the advanced NSCLC or"),
    ("inclusion", "No prior systemic treatment for advanced or metastatic NSCLC"),
    ("inclusion", "Adult patients undergoing colorectal surgery for colorectal cancer."),
    ("inclusion", "EGFR-sensitive mutations (L858R, 19del);"),
    ("exclusion", "Patients with brain metastases in the brain stem"),
    ("inclusion", "Received ≥2 prior lines of systemic therapy, including a platinum-based regimen (single-agent or combination); must have achieved partial response (PR) or stable disease (SD) during or after that platinum-based treatment."),
    ("inclusion", "Patients with mucosal or ocular melanoma are excluded; those with melanoma of unknown primary are also excluded."),
    ("inclusion", "A histological diagnosis of melanoma and at least two in-transit lesions at distinct distances from the primary site."),
    ("inclusion", "Patients have been confirmed by local laboratory to have one of the following EGFR mutations: 19Del or L858R (single or compound)"),
]


@pytest.mark.parametrize("kind,line", FRESH2_ABSTAIN, ids=[str(i) for i in range(len(FRESH2_ABSTAIN))])
def test_fresh2_bad_now_abstains(ex, kind, line):
    assert analyse_line(ex, kind, line)["criterion"] is None


def test_age_range_with_two_bounds(ex):
    c = analyse_line(ex, "inclusion", "Patients aged ≥18 years and ≤75 years")["criterion"]
    assert (c.field, c.op, c.value) == ("age", "between", (18.0, 75.0))


def test_age_bounds_ignore_parenthetical_aside(ex):
    line = "Patients of both sexes, aged ≥18 years and ≤75 years (patients between 70-75 years old will be discussed in committee)."
    c = analyse_line(ex, "inclusion", line)["criterion"]
    assert (c.field, c.op, c.value) == ("age", "between", (18.0, 75.0))
