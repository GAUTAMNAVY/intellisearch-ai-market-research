"""
Company Intelligence Platform — SIC Code to Industry Mapper.

Maps US Standard Industrial Classification (SIC) codes to
(macro_industry, sub_industry) tuples used throughout the pipeline.

Usage:
    from extraction.sic_mapper import sic_to_industries

    result = sic_to_industries("7371")
    # → ("Technology", "Custom software development and programming")
"""

from typing import Optional

# SIC code → (macro_industry, sub_industry)
# Keys are unique 4-digit strings. No duplicates.
SIC_TO_INDUSTRY: dict[str, tuple[str, str]] = {

    # ──────────────────────────────────────────────
    # Technology / IT Services
    # ──────────────────────────────────────────────
    "7371": ("Technology", "Custom software development and programming"),
    "7372": ("Technology", "Prepackaged enterprise software products"),
    "7373": ("Technology", "Computer integrated systems design"),
    "7374": ("Technology", "Data processing and IT outsourcing services"),
    "7375": ("Technology", "Information retrieval and database services"),
    "7376": ("Technology", "IT facilities management services"),
    "7377": ("Technology", "Computer equipment rental and leasing"),
    "7378": ("Technology", "Computer maintenance and repair services"),
    "7379": ("Technology", "IT consulting and computer related services"),
    "5045": ("Technology", "Wholesale computers and peripherals equipment"),
    "5065": ("Technology", "Wholesale electronic parts and equipment"),
    "3674": ("Technology", "Semiconductor and integrated circuit manufacturing"),
    "3672": ("Technology", "Printed circuit board manufacturing"),
    "3661": ("Technology", "Telephone and communications apparatus manufacturing"),
    "3669": ("Technology", "Communications equipment manufacturing"),
    "3679": ("Technology", "Electronic components and accessories"),
    "3699": ("Technology", "Electronic equipment and supplies manufacturing"),
    "3812": ("Technology", "Defense electronics and search detection systems"),
    "3825": ("Technology", "Instruments for measuring and testing electronics"),
    "3827": ("Technology", "Optical instruments and lenses manufacturing"),
    "4813": ("Technology", "Telephone and local telecommunications services"),
    "4899": ("Technology", "Communications and internet services NEC"),
    "4812": ("Technology", "Radiotelephone and wireless communications"),
    "4841": ("Technology", "Cable and broadband internet access services"),
    "3571": ("Technology", "Electronic computers and hardware manufacturing"),
    "3572": ("Technology", "Computer storage devices manufacturing"),
    "3575": ("Technology", "Computer terminals and peripherals manufacturing"),
    "3577": ("Technology", "Computer peripheral equipment NEC"),
    "3579": ("Technology", "Office machines NEC"),
    "3669": ("Technology", "Communications equipment manufacturing NEC"),

    # ──────────────────────────────────────────────
    # Finance
    # ──────────────────────────────────────────────
    "6020": ("Finance", "State commercial banks and trust companies"),
    "6021": ("Finance", "National commercial banks and trust companies"),
    "6022": ("Finance", "State commercial banks - Federal Reserve members"),
    "6035": ("Finance", "Savings institutions federally chartered"),
    "6036": ("Finance", "Savings institutions not federally chartered"),
    "6099": ("Finance", "Functions related to depository banking"),
    "6141": ("Finance", "Personal credit and consumer finance institutions"),
    "6153": ("Finance", "Short-term business credit institutions"),
    "6159": ("Finance", "Federal-sponsored credit agencies"),
    "6199": ("Finance", "Finance and banking services NEC"),
    "6211": ("Finance", "Security brokers dealers and flotation companies"),
    "6282": ("Finance", "Investment advisory and asset management services"),
    "6311": ("Finance", "Life insurance carriers and reinsurance"),
    "6321": ("Finance", "Accident and health insurance carriers"),
    "6331": ("Finance", "Fire marine and casualty insurance"),
    "6351": ("Finance", "Surety insurance carriers"),
    "6411": ("Finance", "Insurance agents brokers and services"),
    "6712": ("Finance", "State chartered banks - Federal Reserve members (Hldg)"),
    "6719": ("Finance", "Holding companies NEC"),
    "6726": ("Finance", "Investment offices NEC and closed-end funds"),

    # ──────────────────────────────────────────────
    # Healthcare
    # ──────────────────────────────────────────────
    "8011": ("Healthcare", "Offices and clinics of medical doctors"),
    "8021": ("Healthcare", "Offices and clinics of dentists"),
    "8049": ("Healthcare", "Offices and clinics of other health practitioners"),
    "8051": ("Healthcare", "Skilled nursing care facilities"),
    "8062": ("Healthcare", "General medical and surgical hospitals"),
    "8071": ("Healthcare", "Medical diagnostic laboratories"),
    "8082": ("Healthcare", "Home health care services"),
    "8099": ("Healthcare", "Health services NEC"),
    "5047": ("Healthcare", "Medical hospital equipment and supplies wholesale"),
    "5122": ("Healthcare", "Drugs and pharmaceutical products wholesale"),
    "2836": ("Healthcare", "Pharmaceutical preparations manufacturing"),
    "2835": ("Healthcare", "In vitro diagnostic substances manufacturing"),
    "2833": ("Healthcare", "Medicinal chemicals and botanical products"),
    "3841": ("Healthcare", "Surgical and medical instruments manufacturing"),
    "3842": ("Healthcare", "Orthopedic prosthetic and surgical appliances"),
    "3845": ("Healthcare", "Electromedical and electrotherapeutic equipment"),
    "8731": ("Healthcare", "Commercial physical and biological research"),
    "8049": ("Healthcare", "Offices of other health practitioners"),

    # ──────────────────────────────────────────────
    # Manufacturing
    # ──────────────────────────────────────────────
    "2000": ("Manufacturing", "Food and kindred products manufacturing"),
    "2011": ("Manufacturing", "Meat packing plants"),
    "2099": ("Manufacturing", "Food preparations NEC"),
    "2100": ("Manufacturing", "Tobacco products manufacturing"),
    "2200": ("Manufacturing", "Textile mill products manufacturing"),
    "2300": ("Manufacturing", "Apparel and finished textile products"),
    "2400": ("Manufacturing", "Lumber and wood products manufacturing"),
    "2500": ("Manufacturing", "Furniture and fixtures manufacturing"),
    "2600": ("Manufacturing", "Paper and allied products manufacturing"),
    "2700": ("Manufacturing", "Printing publishing and allied industries"),
    "2800": ("Manufacturing", "Industrial chemicals and allied products"),
    "2900": ("Manufacturing", "Petroleum refining and related products"),
    "3000": ("Manufacturing", "Rubber and miscellaneous plastics products"),
    "3100": ("Manufacturing", "Leather and leather products manufacturing"),
    "3200": ("Manufacturing", "Stone clay glass and concrete products"),
    "3300": ("Manufacturing", "Primary metal industries manufacturing"),
    "3400": ("Manufacturing", "Fabricated metal products manufacturing"),
    "3440": ("Manufacturing", "Fabricated structural metal manufacturing"),
    "3460": ("Manufacturing", "Metal forgings and stampings"),
    "3490": ("Manufacturing", "Metal services NEC"),
    "3500": ("Manufacturing", "Industrial and commercial machinery EQ"),
    "3559": ("Manufacturing", "Special industry machinery NEC"),
    "3560": ("Manufacturing", "General industrial machinery and equipment"),
    "3590": ("Manufacturing", "Misc industrial and commercial machinery"),
    "3600": ("Manufacturing", "Electronic and electrical equipment"),
    "3620": ("Manufacturing", "Electrical industrial apparatus"),
    "3630": ("Manufacturing", "Household appliances manufacturing"),
    "3640": ("Manufacturing", "Current-carrying wiring devices"),
    "3690": ("Manufacturing", "Electronic components NEC"),
    "3700": ("Manufacturing", "Transportation equipment manufacturing"),
    "3710": ("Manufacturing", "Motor vehicles and equipment"),
    "3720": ("Manufacturing", "Aircraft and parts manufacturing"),
    "3800": ("Manufacturing", "Measuring and controlling instruments"),
    "3900": ("Manufacturing", "Miscellaneous manufacturing industries"),

    # ──────────────────────────────────────────────
    # Construction
    # ──────────────────────────────────────────────
    "1500": ("Construction", "General building contractors residential"),
    "1520": ("Construction", "Single-family residential building construction"),
    "1531": ("Construction", "Operative builders and real estate developers"),
    "1540": ("Construction", "General building contractors industrial buildings"),
    "1600": ("Construction", "Heavy and civil engineering construction"),
    "1620": ("Construction", "Bridge tunnel elevated highway construction"),
    "1700": ("Construction", "Special trade construction contractors"),
    "1711": ("Construction", "Plumbing heating and air conditioning contractors"),
    "1731": ("Construction", "Electrical work and installation contractors"),
    "1741": ("Construction", "Masonry stonework and plastering"),
    "1751": ("Construction", "Carpentry work contractors"),
    "1761": ("Construction", "Roofing siding and sheet metal work"),
    "1771": ("Construction", "Concrete work contractors"),
    "1781": ("Construction", "Water well drilling contractors"),
    "1791": ("Construction", "Structural steel erection contractors"),

    # ──────────────────────────────────────────────
    # Logistics / Transportation
    # ──────────────────────────────────────────────
    "4210": ("Logistics", "Trucking and courier delivery services"),
    "4212": ("Logistics", "Local trucking without storage"),
    "4213": ("Logistics", "Trucking except local freight"),
    "4215": ("Logistics", "Courier services except by air"),
    "4220": ("Logistics", "Public warehousing and storage"),
    "4230": ("Logistics", "Terminal and joint terminal maintenance"),
    "4412": ("Logistics", "Deep sea freight transportation"),
    "4424": ("Logistics", "Deep sea domestic transportation of freight"),
    "4510": ("Logistics", "Scheduled air transportation carriers"),
    "4512": ("Logistics", "Air transportation scheduled passenger"),
    "4522": ("Logistics", "Air transportation nonscheduled charter"),
    "4731": ("Logistics", "Freight transportation arrangement brokers"),
    "4783": ("Logistics", "Packing and crating services"),
    "4789": ("Logistics", "Services incidental to transportation NEC"),

    # ──────────────────────────────────────────────
    # Retail
    # ──────────────────────────────────────────────
    "5200": ("Retail", "Retail stores building materials and hardware"),
    "5211": ("Retail", "Lumber and building material dealers"),
    "5251": ("Retail", "Hardware stores retail"),
    "5300": ("Retail", "General merchandise retail stores"),
    "5311": ("Retail", "Department stores retail"),
    "5331": ("Retail", "Variety stores retail"),
    "5400": ("Retail", "Grocery and food retail stores"),
    "5411": ("Retail", "Grocery stores retail"),
    "5500": ("Retail", "Auto dealers and service stations retail"),
    "5511": ("Retail", "Motor vehicle dealers new and used"),
    "5600": ("Retail", "Apparel and accessory retail stores"),
    "5611": ("Retail", "Men clothing and furnishings retail stores"),
    "5621": ("Retail", "Women clothing retail stores"),
    "5700": ("Retail", "Home furniture furnishings equipment retail"),
    "5712": ("Retail", "Furniture retail stores"),
    "5731": ("Retail", "Radio TV consumer electronics retail"),
    "5800": ("Retail", "Eating and drinking places restaurants"),
    "5812": ("Retail", "Eating places and restaurants retail"),
    "5900": ("Retail", "Miscellaneous retail stores"),
    "5940": ("Retail", "Sporting goods and hobby retail"),
    "5961": ("Retail", "Catalog and mail-order retail"),
    "5999": ("Retail", "Retail stores NEC"),

    # ──────────────────────────────────────────────
    # Education
    # ──────────────────────────────────────────────
    "8200": ("Education", "Educational services"),
    "8211": ("Education", "Elementary and secondary schools"),
    "8221": ("Education", "Colleges universities and professional schools"),
    "8222": ("Education", "Junior colleges and technical institutes"),
    "8231": ("Education", "Libraries and information centers"),
    "8243": ("Education", "Data processing and computer training schools"),
    "8244": ("Education", "Business and secretarial schools"),
    "8249": ("Education", "Vocational and trade schools NEC"),
    "8299": ("Education", "Schools and educational services NEC"),

    # ──────────────────────────────────────────────
    # Energy
    # ──────────────────────────────────────────────
    "1311": ("Energy", "Crude petroleum and natural gas extraction"),
    "1381": ("Energy", "Drilling oil and gas wells services"),
    "1382": ("Energy", "Oil and gas field services NEC"),
    "1389": ("Energy", "Services incidental to oil and gas NEC"),
    "2911": ("Energy", "Petroleum refining"),
    "4911": ("Energy", "Electric services utility"),
    "4931": ("Energy", "Electric and combined services utility"),
    "4941": ("Energy", "Water supply utility"),
    "4961": ("Energy", "Steam and air conditioning supply"),
    "4991": ("Energy", "Cogeneration services and small power producers"),
    "5170": ("Energy", "Petroleum and petroleum products wholesale"),
    "5983": ("Energy", "Fuel oil dealers"),

    # ──────────────────────────────────────────────
    # Agriculture
    # ──────────────────────────────────────────────
    "0100": ("Agriculture", "Crops farming and cultivation"),
    "0110": ("Agriculture", "Cash grains farming"),
    "0130": ("Agriculture", "Field crops except cash grains farming"),
    "0160": ("Agriculture", "Vegetables and melons farming"),
    "0170": ("Agriculture", "Fruits tree nuts and vegetables farming"),
    "0180": ("Agriculture", "Horticultural specialty farming"),
    "0200": ("Agriculture", "Livestock and animal farming"),
    "0291": ("Agriculture", "General livestock farms"),
    "0700": ("Agriculture", "Agricultural services"),
    "0742": ("Agriculture", "Veterinary services for animal specialties"),
    "0800": ("Agriculture", "Forestry and logging"),
    "0900": ("Agriculture", "Fishing hunting and trapping"),

    # ──────────────────────────────────────────────
    # Media
    # ──────────────────────────────────────────────
    "2711": ("Media", "Newspaper publishing and printing"),
    "2721": ("Media", "Periodicals publishing and printing"),
    "2731": ("Media", "Book publishing and printing"),
    "2741": ("Media", "Miscellaneous publishing"),
    "4832": ("Media", "Radio broadcasting stations"),
    "4833": ("Media", "Television broadcasting stations"),
    "7812": ("Media", "Motion picture production and allied services"),
    "7922": ("Media", "Theatrical producers and services"),
    "7941": ("Media", "Sports clubs managers and promoters"),
    "7993": ("Media", "Coin operated amusement devices"),

    # ──────────────────────────────────────────────
    # Professional Services
    # ──────────────────────────────────────────────
    "8111": ("Professional Services", "Legal services and law firms"),
    "8711": ("Professional Services", "Engineering services"),
    "8712": ("Professional Services", "Architectural services"),
    "8713": ("Professional Services", "Surveying services"),
    "8721": ("Professional Services", "Accounting auditing and bookkeeping"),
    "8732": ("Professional Services", "Commercial economic and social research"),
    "8733": ("Professional Services", "Noncommercial research organizations"),
    "8741": ("Professional Services", "Management and administrative services"),
    "8742": ("Professional Services", "Management consulting services"),
    "8743": ("Professional Services", "Public relations services"),
    "8748": ("Professional Services", "Business consulting services NEC"),
    "8999": ("Professional Services", "Services NEC"),
    "7380": ("Professional Services", "Miscellaneous business services"),
    "7381": ("Professional Services", "Investigation guard services security"),
    "7389": ("Professional Services", "Services to buildings miscellaneous"),

    # ──────────────────────────────────────────────
    # Real Estate
    # ──────────────────────────────────────────────
    "6512": ("Real Estate", "Operators of apartment buildings"),
    "6531": ("Real Estate", "Real estate agents managers and brokers"),
    "6541": ("Real Estate", "Title abstract and settlement companies"),
    "6552": ("Real Estate", "Land subdivision and real estate developers"),
    "6798": ("Real Estate", "Real estate investment trusts REIT"),
}


def sic_to_industries(code: str) -> Optional[tuple[str, str]]:
    """
    Map a SIC code string to a (macro_industry, sub_industry) tuple.

    Tries exact match first, then a 4-digit prefix match for codes
    that include sub-suffixes like "7371.0".

    Args:
        code: SIC code as a string (e.g. "7371", "73710", "7371.0").

    Returns:
        Tuple of (macro_industry, sub_industry), or None if not found.
    """
    if not code:
        return None

    cleaned = code.strip().replace(".", "")

    # Exact 4-char match
    result = SIC_TO_INDUSTRY.get(cleaned)
    if result:
        return result

    # Prefix match: take first 4 digits
    if len(cleaned) > 4:
        result = SIC_TO_INDUSTRY.get(cleaned[:4])
        if result:
            return result

    # Try 2-digit division match (broad fallback)
    prefix2 = cleaned[:2]
    for k, v in SIC_TO_INDUSTRY.items():
        if k.startswith(prefix2):
            return v

    return None


def get_all_sic_codes() -> list[str]:
    """Return all known SIC codes."""
    return list(SIC_TO_INDUSTRY.keys())


def get_industries_for_macro(macro: str) -> list[tuple[str, str]]:
    """Return all (sic_code, sub_industry) pairs for a macro industry."""
    return [
        (code, sub)
        for code, (mac, sub) in SIC_TO_INDUSTRY.items()
        if mac.lower() == macro.lower()
    ]
