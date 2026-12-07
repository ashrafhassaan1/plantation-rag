"""Section labels for chunks: the company's full name and the report section(s) a chunk comes from.

Why: list and table pages often never name the company or the topic in their own text. IOI's corporate-information
page lists "AUDITORS BDO PLT" without the word "IOI"; KLK's key-indicators page is a column of single words. Each
report's own contents page says which section every page belongs to, so a chunk can carry that label.

The label is added ONLY to the text BM25 indexes. Dense embeddings are unchanged (a header on the embedded text
hurt dense search in an earlier experiment, NOTES.md section 4), and evidence is still checked on the original
chunk text.

SECTIONS was transcribed from each report's contents page: (first printed page, section title), in page order.
A page belongs to the last section that starts on or before it. IOI's contents page is a two-column spread whose
text comes out scrambled, so its entries were matched to page numbers by their order on the page. As a check, the
first title words were found in the text of the start page for 110 of the 112 entries (the other two: a page that
is not kept, and a statement page that is only a table).
"""

COMPANY_LABEL = {
    "klk_2025": "Kuala Lumpur Kepong Berhad (KLK)",
    "ioi_2025": "IOI Corporation Berhad (IOI)",
    "sdguthrie_2025": "SD Guthrie Berhad (SD Guthrie, formerly Sime Darby Plantation)",
}

SECTIONS = {
    "klk_2025": [
        (2, "Corporate Information"),
        (3, "Annual General Meeting; Financial Calendar"),
        (4, "Key Indicators"),
        (5, "Corporate Profile"),
        (6, "Vision, Mission and Values"),
        (8, "Location of the Group's Operations"),
        (10, "Financial Highlights"),
        (11, "Simplified Group Assets & Liabilities"),
        (12, "Profile of Directors"),
        (17, "Profile of Key Senior Management"),
        (20, "Executive Chairman's Statement"),
        (22, "Management Discussion & Analysis"),
        (50, "Sustainability Statement and Report"),
        (108, "Group Corporate Structure"),
        (111, "Corporate Governance Overview Statement"),
        (127, "Statement on Risk Management & Internal Control"),
        (132, "Audit and Risk Committee Report"),
        (134, "Additional Compliance Information"),
        (136, "Report of the Directors"),
        (141, "Statements of Profit or Loss"),
        (142, "Statements of Other Comprehensive Income"),
        (143, "Statements of Financial Position"),
        (145, "Statements of Changes in Equity"),
        (147, "Statements of Cash Flows"),
        (153, "Notes to the Financial Statements"),
        (240, "Directors' Statement; Statutory Declaration"),
        (241, "Report of the Auditors"),
        (247, "Properties Held by the Group"),
        (255, "Share Price & Volume Traded; Changes in Share Capital"),
    ],
    "ioi_2025": [
        (8, "Who We Are & What We Do"),
        (10, "Global Presence"),
        (11, "Local Presence"),
        (12, "Awards"),
        (14, "Highlights of the Year"),
        (15, "Why Invest in IOI"),
        (18, "Chairman's Statement"),
        (22, "Group Managing Director and Chief Executive's Statement"),
        (30, "Value Creation Model"),
        (32, "Planting Seeds of Tomorrow, Rooted in Resilience"),
        (34, "Material Matters"),
        (39, "External Environment"),
        (44, "Risk Management"),
        (46, "Stakeholders' Engagement"),
        (50, "Strategic Framework"),
        (51, "Strategic Enablers"),
        (54, "Strategic Priorities"),
        (62, "Key Indicators"),
        (63, "Five-Year Financial Highlights"),
        (64, "Group Financial Overview"),
        (66, "Group Performance Highlights"),
        (67, "Group Quarterly Results; Financial Calendar"),
        (68, "Group Financial Review"),
        (70, "Group Business Review: Plantation"),
        (78, "Group Business Review: Resource-Based Manufacturing"),
        (88, "Corporate Information"),
        (89, "Profile of Directors"),
        (94, "Senior Management Team"),
        (101, "Corporate Governance Overview Statement"),
        (122, "Audit and Risk Management Committee Report"),
        (136, "Statement on Risk Management and Internal Control"),
        (143, "Statement of Directors' Interests"),
        (144, "Other Information"),
        (148, "Directors' Report"),
        (155, "Financial Statements"),
        (268, "Group Properties"),
    ],
    "sdguthrie_2025": [
        (2, "The Group at a Glance"),
        (6, "Our People"),
        (10, "Our Integrated Value Chain"),
        (12, "Chairman's Message"),
        (14, "Q&A with the Group Managing Director"),
        (18, "Our Value Creating Business Model"),
        (20, "Stakeholder Engagement: Needs and Expectations"),
        (24, "Our Market Landscape"),
        (28, "Managing Our Key Risks"),
        (32, "Our Strategy Compass"),
        (34, "Chief Financial Officer's Review"),
        (38, "5-Year Group Financial Summary"),
        (39, "Simplified Statements of Financial Position"),
        (40, "Segmental Analysis"),
        (41, "Statement of Value Added & Value Distribution; Quarterly Performance"),
        (42, "3-Year Plantation Statistics"),
        (44, "Financial Calendar"),
        (45, "Investor Relations"),
        (48, "Business Review: Upstream"),
        (52, "SD Guthrie International"),
        (55, "Industrial Development & Renewable Energy"),
        (58, "Innovation & Research"),
        (61, "Human Capital Growth"),
        (64, "A Summary of Our Sustainability Report"),
        (66, "Bursa Prescribed Table"),
        (69, "Corporate Information"),
        (70, "Board of Directors' Profiles"),
        (74, "Senior Leadership Team"),
        (76, "Corporate Governance Overview Statement"),
        (83, "Governance & Audit Committee Report"),
        (86, "Nomination & Remuneration Committee Report"),
        (91, "Sustainability Committee Report"),
        (92, "Board Tender Committee Report"),
        (93, "Risk Management Committee Report"),
        (94, "Statement on Risk Management and Internal Control"),
        (101, "Statement of Responsibility by the Board of Directors"),
        (102, "Additional Compliance Information"),
        (103, "Directors' Report"),
        (108, "Statements of Profit or Loss"),
        (109, "Statements of Comprehensive Income"),
        (110, "Statements of Financial Position"),
        (112, "Statements of Changes in Equity"),
        (114, "Statements of Cash Flows"),
        (120, "Notes to the Financial Statements"),
        (221, "Statement by Directors; Statutory Declaration"),
        (222, "Independent Auditors' Report"),
        (226, "Properties of the Group"),
    ],
}


def section_of(company, page):
    """The title of the section that `page` belongs to, or None if it comes before the first listed section."""
    title = None
    for start, name in SECTIONS.get(company, []):
        if start > page:
            break
        title = name
    return title


def chunk_label(chunk):
    """'<company full name>. Section: <title>; <title>' for the pages a chunk covers."""
    pages = chunk.get("line_pages") or range(chunk.get("page_start", 0), chunk.get("page_end", 0) + 1)
    titles = []
    for page in sorted(set(pages)):
        title = section_of(chunk["company"], page)
        if title and title not in titles:
            titles.append(title)
    label = COMPANY_LABEL.get(chunk["company"], "")
    return f"{label}. Section: {'; '.join(titles)}" if titles else label
