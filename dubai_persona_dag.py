#!/usr/bin/env python3
"""
Dubai Persona DAG Sampler
================================
Implements dependency-aware probabilistic sampling for Dubai-specific persona
records, following the MatrAIx methodology (arXiv:2608.04205).

Each persona is sampled forward through a DAG of 48 Dubai-specific dimensions,
using source-informed priors, parent-dependent adjustments, and compatibility masks.

  p(X_i=v | x_Pa(i)) ~ pi_i(v) * r_i(v; x_Pa(i)) * m_i(v; x_Pa(i))

Usage:
    python dubai_persona_dag_v1.py --n 1000 --output dubai_personas_1k.json
    python dubai_persona_dag_v1.py --n 100 --validate
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from copy import deepcopy
from typing import Any, Optional

# ============================================================
# SECTION 1: Schema Definition — 48 Dubai Dimensions
# ============================================================

DUBAI_SCHEMA = {
    # --- Group 1: Residency & Immigration (7 dims) ---
    "D-04_region_origin": {
        "group": "residency",
        "label_en": "Region of Origin",
        "label_fa": "منطقه مبدأ",
        "values": [
            "GCC", "Levant", "North_Africa", "Sub_Saharan_Africa",
            "South_Asia", "Southeast_Asia", "East_Asia",
            "Central_Asia_CIS", "Western_Europe", "Eastern_Europe",
            "North_America", "South_America", "Oceania"
        ],
        # Priors based on: GMI UAE Population Statistics 2025 + DSC estimates
        "prior": {
            "South_Asia": 0.55, "Southeast_Asia": 0.07,
            "GCC": 0.01, "Levant": 0.07, "North_Africa": 0.06,
            "East_Asia": 0.015, "Central_Asia_CIS": 0.02,
            "Western_Europe": 0.035, "Eastern_Europe": 0.01,
            "North_America": 0.015, "South_America": 0.005,
            "Sub_Saharan_Africa": 0.01, "Oceania": 0.005,
        },
        "parents": [],
        "source": "GMI UAE Population 2025, DSC, Wikipedia Demographics of UAE",
    },
    "D-05_nationality": {
        "group": "residency",
        "label_en": "Nationality Group",
        "label_fa": "گروه ملیتی",
        "values": [
            "Emirati", "Indian", "Pakistani", "Bangladeshi", "Filipino",
            "British", "American", "Egyptian", "Syrian", "Lebanese",
            "Jordanian_Palestinian", "Chinese", "Russian", "Indonesian",
            "Sri_Lankan", "Nepali", "French", "German", "South_African",
            "Iranian", "Moroccan_Tunisian", "East_African", "Other_Arab",
            "Other_Western", "Other_Asian", "Other"
        ],
        # Priors: GMI 2025 + MOFA UAE + Wikipedia
        "prior": {
            "Indian": 0.285, "Emirati": 0.09, "Pakistani": 0.10,
            "Bangladeshi": 0.06, "Filipino": 0.055, "Egyptian": 0.045,
            "British": 0.035, "Syrian": 0.025, "Lebanese": 0.018,
            "Jordanian_Palestinian": 0.02, "American": 0.015,
            "Chinese": 0.012, "Russian": 0.012, "Indonesian": 0.012,
            "Sri_Lankan": 0.012, "Nepali": 0.01, "French": 0.008,
            "German": 0.005, "South_African": 0.005, "Iranian": 0.005,
            "Moroccan_Tunisian": 0.008, "East_African": 0.005,
            "Other_Arab": 0.03, "Other_Western": 0.02,
            "Other_Asian": 0.025, "Other": 0.03,
        },
        "parents": [],
        "source": "GMI 2025, MOFA UAE Facts & Figures, Wikipedia",
    },
    "D-01_visa_type": {
        "group": "residency",
        "label_en": "Visa / Residency Type",
        "label_fa": "نوع ویزا/اقامت",
        "values": [
            "Employment", "Freelance", "Golden_Visa", "Green_Visa",
            "Investor_Partner", "Student", "Dependent", "Property_Owner",
            "Tourist_30d", "Tourist_60d", "Tourist_90d", "Retirement",
            "Domestic_Worker", "Permanent_UAE_National"
        ],
        "prior": {
            "Employment": 0.52, "Dependent": 0.15, "Freelance": 0.04,
            "Golden_Visa": 0.03, "Green_Visa": 0.015, "Investor_Partner": 0.025,
            "Student": 0.035, "Property_Owner": 0.02, "Retirement": 0.005,
            "Domestic_Worker": 0.06, "Tourist_30d": 0.04, "Tourist_60d": 0.02,
            "Tourist_90d": 0.015, "Permanent_UAE_National": 0.035,
        },
        "parents": ["D-05_nationality"],
        "source": "UAE Gov (u.ae), MOHRE, Golden Visa statistics 2025",
    },
    "D-02_residency_duration": {
        "group": "residency",
        "label_en": "Duration of Stay in UAE",
        "label_fa": "مدت اقامت در امارات",
        "values": [
            "New_arrival_under_6mo", "Short_6mo_2y", "Medium_2_5y",
            "Long_5_10y", "Very_long_10y_plus", "Born_in_UAE"
        ],
        "prior": {
            "New_arrival_under_6mo": 0.10, "Short_6mo_2y": 0.20,
            "Medium_2_5y": 0.25, "Long_5_10y": 0.25,
            "Very_long_10y_plus": 0.18, "Born_in_UAE": 0.02,
        },
        "parents": ["D-01_visa_type"],
        "source": "Estimated from visa renewal data patterns",
    },
    "D-03_visa_renewals": {
        "group": "residency",
        "label_en": "Number of Visa Renewals",
        "label_fa": "تعداد تمدید ویزا",
        "values": ["First_time", "2_3_times", "4_6_times", "7_plus_times"],
        "prior": {
            "First_time": 0.25, "2_3_times": 0.35,
            "4_6_times": 0.25, "7_plus_times": 0.15,
        },
        "parents": ["D-02_residency_duration"],
        "source": "Derived from D-02",
    },
    "D-06_reason_dubai": {
        "group": "residency",
        "label_en": "Reason for Choosing Dubai",
        "label_fa": "دلیل انتخاب دبی",
        "values": [
            "Employment", "Business_Investment", "Family_reunion",
            "Education", "Tax_benefits", "Safety_Security",
            "Lifestyle", "Tourism_transition", "Birth"
        ],
        "prior": {
            "Employment": 0.45, "Business_Investment": 0.12,
            "Family_reunion": 0.10, "Education": 0.08,
            "Tax_benefits": 0.07, "Safety_Security": 0.08,
            "Lifestyle": 0.05, "Tourism_transition": 0.03, "Birth": 0.02,
        },
        "parents": ["D-05_nationality", "D-01_visa_type"],
        "source": "HSBC Expat Explorer, InterNations, estimated",
    },
    "D-07_future_plan": {
        "group": "residency",
        "label_en": "Future Plans",
        "label_fa": "برنامه آینده",
        "values": [
            "Settle_permanently", "Stay_5_10y", "Stay_2_5y",
            "Stay_under_2y", "Undecided", "Leaving_within_1y"
        ],
        "prior": {
            "Settle_permanently": 0.15, "Stay_5_10y": 0.25,
            "Stay_2_5y": 0.25, "Stay_under_2y": 0.15,
            "Undecided": 0.12, "Leaving_within_1y": 0.08,
        },
        "parents": ["D-02_residency_duration", "D-06_reason_dubai"],
        "source": "Expat survey aggregates, estimated",
    },

    # --- Group 2: Employment & Economy (11 dims) ---
    "D-08_employer_type": {
        "group": "employment",
        "label_en": "Employer Type",
        "label_fa": "نوع کارفرما",
        "values": [
            "Government", "Semi_Government", "Multinational",
            "Local_Private", "Free_Zone_Company", "Startup",
            "Self_Employed", "Not_Employed"
        ],
        "prior": {
            "Government": 0.06, "Semi_Government": 0.08,
            "Multinational": 0.18, "Local_Private": 0.30,
            "Free_Zone_Company": 0.15, "Startup": 0.08,
            "Self_Employed": 0.07, "Not_Employed": 0.08,
        },
        "parents": ["D-01_visa_type"],
        "source": "MOHRE, FCSC Labour Force Survey",
    },
    "D-09_industry": {
        "group": "employment",
        "label_en": "Industry",
        "label_fa": "صنعت",
        "values": [
            "Real_Estate_Property", "Oil_Gas", "Financial_Services",
            "Tourism_Hospitality", "Logistics_Trade", "Technology",
            "Healthcare", "Construction", "Retail", "Government_Admin",
            "Education", "Media_Marketing", "Aviation", "Legal",
            "Manufacturing", "F_B", "Domestic_Work", "Other"
        ],
        "prior": {
            "Real_Estate_Property": 0.08, "Oil_Gas": 0.03,
            "Financial_Services": 0.07, "Tourism_Hospitality": 0.10,
            "Logistics_Trade": 0.10, "Technology": 0.08,
            "Healthcare": 0.06, "Construction": 0.12,
            "Retail": 0.08, "Government_Admin": 0.06,
            "Education": 0.05, "Media_Marketing": 0.03,
            "Aviation": 0.03, "Legal": 0.015, "Manufacturing": 0.02,
            "F_B": 0.04, "Domestic_Work": 0.03, "Other": 0.015,
        },
        "parents": ["D-08_employer_type", "D-05_nationality"],
        "source": "FCSC, Wikipedia Economy of UAE (Services 78%, Industry 15%, Ag 7%)",
    },
    "D-10_contract_type": {
        "group": "employment",
        "label_en": "Contract Type",
        "label_fa": "نوع قرارداد",
        "values": [
            "Unlimited", "Limited_2_3y", "Freelance_Project",
            "Part_time", "Probation", "Commission_based", "NA"
        ],
        "prior": {
            "Unlimited": 0.45, "Limited_2_3y": 0.25,
            "Freelance_Project": 0.08, "Part_time": 0.07,
            "Probation": 0.05, "Commission_based": 0.05, "NA": 0.05,
        },
        "parents": ["D-08_employer_type"],
        "source": "MOHRE, estimated",
    },
    "D-11_salary_aed": {
        "group": "employment",
        "label_en": "Monthly Salary (AED)",
        "label_fa": "سطح حقوق (درهم/ماه)",
        "values": [
            "Under_5K", "5K_10K", "10K_15K", "15K_25K",
            "25K_35K", "35K_50K", "50K_100K", "Over_100K"
        ],
        "prior": {
            "Under_5K": 0.15, "5K_10K": 0.20, "10K_15K": 0.18,
            "15K_25K": 0.20, "25K_35K": 0.12, "35K_50K": 0.08,
            "50K_100K": 0.05, "Over_100K": 0.02,
        },
        "parents": ["D-09_industry", "D-08_employer_type", "D-05_nationality"],
        "source": "FCSC UAESTAT, Expatica, LinkedIn (median AED 10K UAE, mean 16K; Dubai mean 21.5K)",
    },
    "D-12_benefits": {
        "group": "employment",
        "label_en": "Employee Benefits",
        "label_fa": "مزایای جانبی",
        "values": [
            "Housing_allowance", "Transport_allowance", "Education_allowance",
            "Health_insurance", "Annual_flight_ticket",
            "End_of_service_gratuity", "None"
        ],
        # Multi-select: we model as single primary benefit for sampling
        "prior": {
            "Housing_allowance": 0.20, "Transport_allowance": 0.08,
            "Education_allowance": 0.05, "Health_insurance": 0.35,
            "Annual_flight_ticket": 0.15, "End_of_service_gratuity": 0.12,
            "None": 0.05,
        },
        "parents": ["D-11_salary_aed", "D-08_employer_type"],
        "source": "MOHRE, expat surveys, estimated",
    },
    "D-13_company_housing": {
        "group": "employment",
        "label_en": "Company-Provided Housing",
        "label_fa": "مسکن شرکتی",
        "values": [
            "Company_villa", "Company_apartment",
            "Shared_company_accommodation", "No_company_housing"
        ],
        "prior": {
            "Company_villa": 0.03, "Company_apartment": 0.07,
            "Shared_company_accommodation": 0.10, "No_company_housing": 0.80,
        },
        "parents": ["D-11_salary_aed", "D-08_employer_type"],
        "source": "MOHRE, estimated",
    },
    "D-14_remittance_freq": {
        "group": "employment",
        "label_en": "Remittance Frequency",
        "label_fa": "فرکانس ارسال حواله",
        "values": ["Monthly_regular", "Quarterly", "Occasional", "Never"],
        "prior": {
            "Monthly_regular": 0.35, "Quarterly": 0.20,
            "Occasional": 0.15, "Never": 0.30,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality"],
        "source": "Ken Research (UAE remittance $45B 2025), World Bank",
    },
    "D-15_remittance_amount": {
        "group": "employment",
        "label_en": "Monthly Remittance (AED)",
        "label_fa": "مبلغ حواله ماهانه",
        "values": [
            "Under_1K", "1K_3K", "3K_5K", "5K_10K", "Over_10K", "NA"
        ],
        "prior": {
            "Under_1K": 0.20, "1K_3K": 0.25, "3K_5K": 0.20,
            "5K_10K": 0.15, "Over_10K": 0.05, "NA": 0.15,
        },
        "parents": ["D-14_remittance_freq", "D-11_salary_aed"],
        "source": "World Bank Bilateral Estimates, estimated",
    },
    "D-16_debt_type": {
        "group": "employment",
        "label_en": "Active Debt Type",
        "label_fa": "نوع بدهی فعال",
        "values": [
            "Car_loan", "Personal_loan", "Credit_card",
            "Mortgage", "Multiple", "None"
        ],
        "prior": {
            "Car_loan": 0.18, "Personal_loan": 0.15, "Credit_card": 0.12,
            "Mortgage": 0.08, "Multiple": 0.10, "None": 0.37,
        },
        "parents": ["D-11_salary_aed"],
        "source": "CB UAE reports, estimated",
    },
    "D-17_banking_type": {
        "group": "employment",
        "label_en": "Banking Type",
        "label_fa": "نوع بانکداری",
        "values": ["Conventional", "Islamic", "Both", "None"],
        "prior": {
            "Conventional": 0.55, "Islamic": 0.22, "Both": 0.18, "None": 0.05,
        },
        "parents": ["D-05_nationality", "D-11_salary_aed"],
        "source": "CB UAE (Islamic banking ~20-25% market share)",
    },
    "D-18_investment": {
        "group": "employment",
        "label_en": "Investment in Dubai",
        "label_fa": "سرمایه‌گذاری در دبی",
        "values": [
            "Real_estate_buy_to_let", "Off_plan_property",
            "Stocks_DFM_ADX", "Crypto", "Gold",
            "Business", "None"
        ],
        "prior": {
            "Real_estate_buy_to_let": 0.10, "Off_plan_property": 0.05,
            "Stocks_DFM_ADX": 0.04, "Crypto": 0.06, "Gold": 0.04,
            "Business": 0.05, "None": 0.66,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality"],
        "source": "Knight Frank, William Blair (DLD AED 275B sales 2024)",
    },

    # --- Group 3: Housing & Location (7 dims) ---
    "D-19_housing_type": {
        "group": "housing",
        "label_en": "Housing Type",
        "label_fa": "نوع مسکن",
        "values": [
            "Villa", "Apartment_Studio", "Apartment_1BR", "Apartment_2BR",
            "Apartment_3BR_plus", "Townhouse", "Hotel_aparthotel",
            "Shared_bedspace", "Labor_camp", "Company_provided", "With_family"
        ],
        "prior": {
            "Villa": 0.08, "Apartment_Studio": 0.12, "Apartment_1BR": 0.15,
            "Apartment_2BR": 0.18, "Apartment_3BR_plus": 0.14,
            "Townhouse": 0.04, "Hotel_aparthotel": 0.03,
            "Shared_bedspace": 0.08, "Labor_camp": 0.06,
            "Company_provided": 0.06, "With_family": 0.06,
        },
        "parents": ["D-11_salary_aed", "D-25_household"],
        "source": "Cavendish Maxwell 2025 (apartments 72.4%), Mordor Intelligence, DLD",
    },
    "D-20_ownership": {
        "group": "housing",
        "label_en": "Ownership Status",
        "label_fa": "وضعیت مالکیت",
        "values": [
            "Owner_occupier", "Renter", "Company_provided",
            "Living_with_family", "Other"
        ],
        "prior": {
            "Owner_occupier": 0.15, "Renter": 0.72,
            "Company_provided": 0.08, "Living_with_family": 0.04,
            "Other": 0.01,
        },
        "parents": ["D-11_salary_aed", "D-19_housing_type"],
        "source": "DLD, Knight Frank (~85% renter estimate)",
    },
    "D-21_neighborhood": {
        "group": "housing",
        "label_en": "Primary Neighborhood in Dubai",
        "label_fa": "محله اصلی در دبی",
        "values": [
            "Downtown_Burj_Khalifa", "Dubai_Marina_JBR", "Palm_Jumeirah",
            "JVC_JVT", "Business_Bay", "Deira", "Bur_Dubai",
            "Al_Barsha", "Mirdif", "Al_Qusais", "Silicon_Oasis_DIP",
            "Al_Furjan", "Damac_Hills", "Arabian_Ranches",
            "Discovery_Gardens", "International_City", "DIFC",
            "Al_Karama", "Umm_Suqeim", "Other_Dubai",
            "Outside_Dubai_commuter"
        ],
        "prior": {
            "Downtown_Burj_Khalifa": 0.06, "Dubai_Marina_JBR": 0.10,
            "Palm_Jumeirah": 0.04, "JVC_JVT": 0.10,
            "Business_Bay": 0.08, "Deira": 0.06, "Bur_Dubai": 0.05,
            "Al_Barsha": 0.05, "Mirdif": 0.04, "Al_Qusais": 0.05,
            "Silicon_Oasis_DIP": 0.05, "Al_Furjan": 0.04,
            "Damac_Hills": 0.03, "Arabian_Ranches": 0.02,
            "Discovery_Gardens": 0.04, "International_City": 0.04,
            "DIFC": 0.02, "Al_Karama": 0.03, "Umm_Suqeim": 0.02,
            "Other_Dubai": 0.04, "Outside_Dubai_commuter": 0.04,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality"],
        "source": "DLD transaction data, Bayut, Property Finder reports",
    },
    "D-22_city": {
        "group": "housing",
        "label_en": "City of Residence",
        "label_fa": "شهر اقامت",
        "values": [
            "Dubai_main", "Sharjah_commuter", "Ajman_commuter",
            "Abu_Dhabi_commuter", "RAK", "Other_emirate"
        ],
        "prior": {
            "Dubai_main": 0.78, "Sharjah_commuter": 0.12,
            "Ajman_commuter": 0.04, "Abu_Dhabi_commuter": 0.03,
            "RAK": 0.02, "Other_emirate": 0.01,
        },
        "parents": ["D-11_salary_aed", "D-21_neighborhood"],
        "source": "DSC, RTA commuter data",
    },
    "D-23_commute_time": {
        "group": "housing",
        "label_en": "One-way Commute Time",
        "label_fa": "طول commute (یک‌طرفه)",
        "values": [
            "Under_15min", "15_30min", "30_45min", "45_60min",
            "60_90min", "Over_90min"
        ],
        "prior": {
            "Under_15min": 0.20, "15_30min": 0.30, "30_45min": 0.25,
            "45_60min": 0.15, "60_90min": 0.07, "Over_90min": 0.03,
        },
        "parents": ["D-22_city", "D-21_neighborhood"],
        "source": "RTA 2024 (747M riders), Chaudhry 2025",
    },
    "D-24_transport": {
        "group": "housing",
        "label_en": "Primary Transport Mode",
        "label_fa": "وسایل نقلیه اصلی",
        "values": [
            "Personal_car_owned", "Personal_car_leased",
            "Careem_Hala_ridehail", "Taxi", "Metro_Bus",
            "Company_transport", "Walking_Bicycle", "Motorcycle"
        ],
        "prior": {
            "Personal_car_owned": 0.45, "Personal_car_leased": 0.08,
            "Careem_Hala_ridehail": 0.12, "Taxi": 0.05,
            "Metro_Bus": 0.16, "Company_transport": 0.08,
            "Walking_Bicycle": 0.04, "Motorcycle": 0.02,
        },
        "parents": ["D-11_salary_aed", "D-22_city", "D-05_nationality"],
        "source": "RTA 2024 (Metro 37% of PT, 275.4M passengers), Chaudhry 2024",
    },
    "D-25_household": {
        "group": "housing",
        "label_en": "Household Composition",
        "label_fa": "ترکیب خانوار",
        "values": [
            "Lives_alone", "With_spouse", "Nuclear_family_2_4",
            "Extended_family_5_plus", "Shared_roommates", "Company_barracks"
        ],
        "prior": {
            "Lives_alone": 0.18, "With_spouse": 0.15,
            "Nuclear_family_2_4": 0.30, "Extended_family_5_plus": 0.12,
            "Shared_roommates": 0.15, "Company_barracks": 0.10,
        },
        "parents": ["D-01_visa_type", "D-11_salary_aed"],
        "source": "DSC Household Survey, estimated",
    },

    # --- Group 4: Culture, Religion & Lifestyle (11 dims) ---
    "D-26_religion": {
        "group": "culture",
        "label_en": "Religion",
        "label_fa": "دین",
        "values": [
            "Islam_Sunni", "Islam_Shiia", "Christianity", "Hinduism",
            "Buddhism", "Sikhism", "Jainism", "Other", "None_Agnostic"
        ],
        "prior": {
            "Islam_Sunni": 0.57, "Islam_Shiia": 0.15,
            "Christianity": 0.13, "Hinduism": 0.07,
            "Buddhism": 0.03, "Sikhism": 0.015, "Jainism": 0.01,
            "Other": 0.01, "None_Agnostic": 0.015,
        },
        "parents": ["D-05_nationality"],
        "source": "Wikipedia Religion in UAE, ARDA, UAE Embassy (Islam 74.5%, Christian 12.9%, Hindu 6.2%, Buddhist 3.2%)",
    },
    "D-27_religiosity": {
        "group": "culture",
        "label_en": "Level of Religious Observance",
        "label_fa": "سطح التزام مذهبی",
        "values": [
            "Very_observant", "Moderately_observant",
            "Culturally_affiliated", "Non_practicing", "NA"
        ],
        "prior": {
            "Very_observant": 0.15, "Moderately_observant": 0.30,
            "Culturally_affiliated": 0.25, "Non_practicing": 0.15, "NA": 0.15,
        },
        "parents": ["D-26_religion"],
        "source": "Estimated, Reddit UAE threads, cultural reports. GAP: needs survey.",
    },
    "D-28_dietary": {
        "group": "culture",
        "label_en": "Dietary Requirements",
        "label_fa": "ملاحظات غذایی",
        "values": [
            "Halal_only", "Vegetarian", "Vegan", "No_beef",
            "No_pork", "Gluten_free", "Nut_allergy", "No_restriction"
        ],
        "prior": {
            "Halal_only": 0.65, "Vegetarian": 0.10, "Vegan": 0.02,
            "No_beef": 0.03, "No_pork": 0.08, "Gluten_free": 0.01,
            "Nut_allergy": 0.01, "No_restriction": 0.10,
        },
        "parents": ["D-26_religion", "D-05_nationality"],
        "source": "Derived from D-26 + D-05, cultural knowledge",
    },
    "D-29_spoken_languages": {
        "group": "culture",
        "label_en": "Primary Spoken Language",
        "label_fa": "زبان محاوره اصلی",
        "values": [
            "Arabic_native", "Arabic_conversational", "English_native",
            "English_conversational", "Hindi_Urdu", "Tagalog",
            "Malayalam", "Bengali", "Russian", "Mandarin",
            "Farsi_Dari", "French", "Other"
        ],
        "prior": {
            "Arabic_native": 0.06, "Arabic_conversational": 0.04,
            "English_native": 0.04, "English_conversational": 0.20,
            "Hindi_Urdu": 0.35, "Tagalog": 0.05,
            "Malayalam": 0.08, "Bengali": 0.05,
            "Russian": 0.02, "Mandarin": 0.015,
            "Farsi_Dari": 0.01, "French": 0.008, "Other": 0.087,
        },
        "parents": ["D-05_nationality"],
        "source": "Derived from nationality distribution, census language data",
    },
    "D-30_arabic_proficiency": {
        "group": "culture",
        "label_en": "Arabic Proficiency",
        "label_fa": "پیشرفت عربی",
        "values": [
            "Native", "Advanced_C1_C2", "Intermediate_B1_B2",
            "Basic_A1_A2", "None"
        ],
        "prior": {
            "Native": 0.08, "Advanced_C1_C2": 0.04,
            "Intermediate_B1_B2": 0.10, "Basic_A1_A2": 0.15,
            "None": 0.63,
        },
        "parents": ["D-05_nationality", "D-29_spoken_languages"],
        "source": "Derived from nationality + language, estimated",
    },
    "D-31_education_location": {
        "group": "culture",
        "label_en": "Education Location",
        "label_fa": "محیط آموزشی",
        "values": [
            "Educated_in_UAE", "Educated_home_country",
            "Educated_western", "Educated_multiple_countries"
        ],
        "prior": {
            "Educated_in_UAE": 0.20, "Educated_home_country": 0.45,
            "Educated_western": 0.20, "Educated_multiple_countries": 0.15,
        },
        "parents": ["D-05_nationality", "D-02_residency_duration"],
        "source": "DSC, KHDA, estimated. GAP: needs survey.",
    },
    "D-32_school_type": {
        "group": "culture",
        "label_en": "Children School Type",
        "label_fa": "نوع مدرسه فرزندان",
        "values": [
            "Government_school", "Private_Indian_CBSE_ICSE",
            "Private_British", "Private_American", "Private_IB",
            "Private_Arabic", "No_school_age_children"
        ],
        "prior": {
            "Government_school": 0.05, "Private_Indian_CBSE_ICSE": 0.25,
            "Private_British": 0.30, "Private_American": 0.12,
            "Private_IB": 0.08, "Private_Arabic": 0.05,
            "No_school_age_children": 0.15,
        },
        "parents": ["D-05_nationality", "D-11_salary_aed"],
        "source": "GEMS Education, KHDA (British 36% = 80 schools, Indian 3rd, Private ~90%)",
    },
    "D-33_seasonal_lifestyle": {
        "group": "culture",
        "label_en": "Seasonal Lifestyle Pattern",
        "label_fa": "سبک زندگی فصلی",
        "values": [
            "Summer_indoor_mall_cinema", "Summer_travel_escape",
            "Winter_outdoor_beach_desert", "Year_round_indoor_worker",
            "Year_round_active"
        ],
        "prior": {
            "Summer_indoor_mall_cinema": 0.25, "Summer_travel_escape": 0.15,
            "Winter_outdoor_beach_desert": 0.20, "Year_round_indoor_worker": 0.25,
            "Year_round_active": 0.15,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality"],
        "source": "Cultural knowledge, RTA seasonal data. GAP: needs survey.",
    },
    "D-34_cultural_celebrations": {
        "group": "culture",
        "label_en": "Cultural Celebrations",
        "label_fa": "جشن‌های فرهنگی",
        "values": [
            "Ramadan_Eid_observant", "Ramadan_Eid_casual",
            "Diwali_celebration", "Christmas_celebration",
            "Nowruz_celebration", "Onam_Pongal", "Other_cultural", "None"
        ],
        "prior": {
            "Ramadan_Eid_observant": 0.40, "Ramadan_Eid_casual": 0.20,
            "Diwali_celebration": 0.12, "Christmas_celebration": 0.08,
            "Nowruz_celebration": 0.02, "Onam_Pongal": 0.05,
            "Other_cultural": 0.03, "None": 0.10,
        },
        "parents": ["D-26_religion", "D-05_nationality"],
        "source": "Derived from religion + nationality proxy",
    },
    "D-35_dress_preference": {
        "group": "culture",
        "label_en": "Public Dress Preference",
        "label_fa": "ترجیح لباس (در ملأ عام)",
        "values": [
            "Traditional_Abaya_Kandura", "Modest_western",
            "Casual_western", "Business_formal", "National_for_occasions"
        ],
        "prior": {
            "Traditional_Abaya_Kandura": 0.15, "Modest_western": 0.30,
            "Casual_western": 0.35, "Business_formal": 0.12,
            "National_for_occasions": 0.08,
        },
        "parents": ["D-05_nationality", "D-27_religiosity"],
        "source": "Estimated. GAP: needs survey.",
    },
    "D-36_cultural_integration": {
        "group": "culture",
        "label_en": "Cultural Integration Level",
        "label_fa": "سطح یکپارچگی فرهنگی",
        "values": [
            "Strongly_home_culture", "Bicultural_home_UAE",
            "Highly_UAE_integrated", "Global_citizen"
        ],
        "prior": {
            "Strongly_home_culture": 0.30, "Bicultural_home_UAE": 0.35,
            "Highly_UAE_integrated": 0.20, "Global_citizen": 0.15,
        },
        "parents": ["D-02_residency_duration", "D-05_nationality"],
        "source": "HSBC Expat Explorer, InterNations. GAP: needs survey.",
    },

    # --- Group 5: Digital & Consumer (9 dims) ---
    "D-37_apps": {
        "group": "digital",
        "label_en": "Primary App Usage",
        "label_fa": "اپلیکیشن‌های پرکاربرد",
        "values": [
            "Dubai_Now", "Careem", "Hala_Taxi", "Talabat",
            "Noon", "Amazon_AE", "Carriage", "Instashop",
            "Property_Finder_Bayut", "RTA_Smart_Drive", "Banking_app",
            "WhatsApp", "Telegram"
        ],
        # Modeled as single primary app for DAG sampling
        "prior": {
            "Dubai_Now": 0.05, "Careem": 0.15, "Hala_Taxi": 0.05,
            "Talabat": 0.18, "Noon": 0.10, "Amazon_AE": 0.08,
            "Carriage": 0.03, "Instashop": 0.04,
            "Property_Finder_Bayut": 0.04, "RTA_Smart_Drive": 0.04,
            "Banking_app": 0.08, "WhatsApp": 0.10, "Telegram": 0.06,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality", "D-24_transport"],
        "source": "Gorevly, Rest of World (Talabat 60-70% delivery), App Store",
    },
    "D-38_payment_method": {
        "group": "digital",
        "label_en": "Preferred Payment Method",
        "label_fa": "روش پرداخت ترجیحی",
        "values": [
            "Credit_card", "Debit_card", "Cash",
            "Apple_Pay_Google_Pay", "Tabby_BNPL", "Bank_transfer", "Crypto"
        ],
        "prior": {
            "Credit_card": 0.28, "Debit_card": 0.20, "Cash": 0.18,
            "Apple_Pay_Google_Pay": 0.15, "Tabby_BNPL": 0.10,
            "Bank_transfer": 0.06, "Crypto": 0.03,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality"],
        "source": "Worldpay Global Payments Report 2025 (digital wallet 42% online 2027 forecast, digital 49% MEA 2024)",
    },
    "D-39_price_sensitivity": {
        "group": "digital",
        "label_en": "Price Sensitivity",
        "label_fa": "حساسیت قیمت",
        "values": [
            "Very_price_sensitive", "Moderate", "Low_sensitivity",
            "Premium_only", "Status_driven"
        ],
        "prior": {
            "Very_price_sensitive": 0.20, "Moderate": 0.35,
            "Low_sensitivity": 0.25, "Premium_only": 0.12,
            "Status_driven": 0.08,
        },
        "parents": ["D-11_salary_aed"],
        "source": "Numbeo, estimated. GAP: partial.",
    },
    "D-40_shopping_style": {
        "group": "digital",
        "label_en": "Shopping Style",
        "label_fa": "سبک خرید",
        "values": [
            "Mall_enthusiast", "Occasional_mall", "Online_first",
            "Hybrid", "Discount_hunter", "Luxury_boutique"
        ],
        "prior": {
            "Mall_enthusiast": 0.20, "Occasional_mall": 0.20,
            "Online_first": 0.22, "Hybrid": 0.18,
            "Discount_hunter": 0.12, "Luxury_boutique": 0.08,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality"],
        "source": "Mordor Intelligence, mall footfall data, estimated",
    },
    "D-41_dining_preference": {
        "group": "digital",
        "label_en": "Dining-Out Preference",
        "label_fa": "ترجیح غذای بیرون",
        "values": [
            "Street_food_Shawarma", "Casual_50_100_AED",
            "Mid_range_100_250_AED", "Fine_dining_250_plus_AED",
            "Hotel_brunch", "Home_cooking_dominant", "Delivery_apps_dominant"
        ],
        "prior": {
            "Street_food_Shawarma": 0.15, "Casual_50_100_AED": 0.25,
            "Mid_range_100_250_AED": 0.18, "Fine_dining_250_plus_AED": 0.07,
            "Hotel_brunch": 0.05, "Home_cooking_dominant": 0.18,
            "Delivery_apps_dominant": 0.12,
        },
        "parents": ["D-11_salary_aed", "D-28_dietary"],
        "source": "Talabat/Careem aggregate data, cultural knowledge",
    },
    "D-42_healthcare_preference": {
        "group": "digital",
        "label_en": "Healthcare Preference",
        "label_fa": "رفتار سلامت",
        "values": [
            "Government_hospital_clinic", "Private_basic_insurance",
            "Private_premium_insurance", "No_insurance_self_pay",
            "Medical_tourist", "Alternative_medicine"
        ],
        "prior": {
            "Government_hospital_clinic": 0.15, "Private_basic_insurance": 0.40,
            "Private_premium_insurance": 0.25, "No_insurance_self_pay": 0.05,
            "Medical_tourist": 0.05, "Alternative_medicine": 0.10,
        },
        "parents": ["D-11_salary_aed", "D-01_visa_type"],
        "source": "DHA (49.6M claims 2025), ISAHD mandatory insurance, EBP AED 150K for <4K salary",
    },
    "D-43_leisure_activities": {
        "group": "digital",
        "label_en": "Leisure Activities",
        "label_fa": "فعالیت‌های اوقات فراغت",
        "values": [
            "Beach_water_sports", "Desert_safari", "Cricket",
            "Football", "Golf", "Padel", "Gym_fitness",
            "Mall_cinema", "Gaming", "Brunch_socializing",
            "Cycling_AlQudra"
        ],
        "prior": {
            "Beach_water_sports": 0.10, "Desert_safari": 0.05,
            "Cricket": 0.10, "Football": 0.08, "Golf": 0.03,
            "Padel": 0.06, "Gym_fitness": 0.15, "Mall_cinema": 0.18,
            "Gaming": 0.10, "Brunch_socializing": 0.08,
            "Cycling_AlQudra": 0.07,
        },
        "parents": ["D-11_salary_aed", "D-05_nationality", "D-33_seasonal_lifestyle"],
        "source": "RTA, DEWA seasonal, cultural knowledge. GAP: partial.",
    },
    "D-44_gov_services": {
        "group": "digital",
        "label_en": "Government Services Usage",
        "label_fa": "استفاده از خدمات دولتی",
        "values": [
            "Fully_online", "Mostly_online", "Mixed",
            "Mostly_in_person", "Never_used"
        ],
        "prior": {
            "Fully_online": 0.30, "Mostly_online": 0.30,
            "Mixed": 0.25, "Mostly_in_person": 0.10,
            "Never_used": 0.05,
        },
        "parents": ["D-30_arabic_proficiency", "D-45_tech_familiarity", "D-01_visa_type"],
        "source": "Digital Dubai, Dubai Now app stats, estimated",
    },
    "D-45_tech_familiarity": {
        "group": "digital",
        "label_en": "Tech/AI Familiarity",
        "label_fa": "آشنایی با فناوری",
        "values": [
            "AI_power_user", "Tech_savvy", "Average_user",
            "Basic_user", "Tech_avoidant"
        ],
        "prior": {
            "AI_power_user": 0.08, "Tech_savvy": 0.22,
            "Average_user": 0.40, "Basic_user": 0.22,
            "Tech_avoidant": 0.08,
        },
        "parents": ["D-09_industry", "D-11_salary_aed"],
        "source": "Derived from industry + salary proxy",
    },

    # --- Group 6: Health & Accessibility (3 dims) ---
    "D-46_insurance_type": {
        "group": "health",
        "label_en": "Health Insurance Type",
        "label_fa": "نوع بیمه",
        "values": [
            "EBP_basic", "Enhanced_plan", "Comprehensive_premium",
            "No_insurance", "Gov_provided", "Employer_unknown_tier"
        ],
        "prior": {
            "EBP_basic": 0.20, "Enhanced_plan": 0.30,
            "Comprehensive_premium": 0.20, "No_insurance": 0.05,
            "Gov_provided": 0.10, "Employer_unknown_tier": 0.15,
        },
        "parents": ["D-11_salary_aed", "D-08_employer_type"],
        "source": "DHA, ISAHD law (mandatory insurance), EBP AED 150K for <AED 4K, market ~$7.85B 2024",
    },
    "D-47_dental_visit": {
        "group": "health",
        "label_en": "Dental Visit Frequency",
        "label_fa": "فرکانس ویزیت دندانپزشکی",
        "values": [
            "Regular_6monthly", "Annual", "When_needed",
            "Avoids_dentist", "Dental_tourist"
        ],
        "prior": {
            "Regular_6monthly": 0.15, "Annual": 0.25,
            "When_needed": 0.35, "Avoids_dentist": 0.20,
            "Dental_tourist": 0.05,
        },
        "parents": ["D-11_salary_aed", "D-46_insurance_type"],
        "source": "DHA claims data, estimated. GAP: partial.",
    },
    "D-48_mental_health_access": {
        "group": "health",
        "label_en": "Mental Health Access",
        "label_fa": "دسترسی سلامت روان",
        "values": [
            "Has_therapist", "Interested_no_access",
            "Cultural_barrier", "Financial_barrier",
            "Not_interested", "Informal_support"
        ],
        "prior": {
            "Has_therapist": 0.05, "Interested_no_access": 0.15,
            "Cultural_barrier": 0.20, "Financial_barrier": 0.15,
            "Not_interested": 0.25, "Informal_support": 0.20,
        },
        "parents": ["D-11_salary_aed", "D-26_religion", "D-05_nationality"],
        "source": "Estimated. GAP: CRITICAL - needs dedicated survey.",
    },
}

# ============================================================
# SECTION 2: DAG Edges & Topological Sort
# ============================================================

def build_topological_order() -> list[str]:
    """Kahn's algorithm for topological sort over the 48 Dubai dimensions."""
    in_degree = defaultdict(int)
    adj = defaultdict(list)
    all_dims = list(DUBAI_SCHEMA.keys())

    for dim_id, dim_def in DUBAI_SCHEMA.items():
        for parent in dim_def["parents"]:
            adj[parent].append(dim_id)
            in_degree[dim_id] += 1

    queue = [d for d in all_dims if in_degree[d] == 0]
    order = []

    while queue:
        node = queue.pop(0)
        order.append(node)
        for child in adj[node]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    if len(order) != len(all_dims):
        missing = set(all_dims) - set(order)
        raise ValueError(f"Cycle detected! Unresolved dims: {missing}")

    return order


# ============================================================
# SECTION 3: Compatibility Rules (Hard Constraints)
# ============================================================

COMPATIBILITY_RULES: dict[str, callable] = {
    # --- Residency ---
    "D-01_visa_type": lambda persona: _mask_visa(persona),
    "D-02_residency_duration": lambda persona: _mask_duration(persona),
    "D-03_visa_renewals": lambda persona: _mask_renewals(persona),
    "D-26_religion": lambda persona: _mask_religion(persona),
    "D-28_dietary": lambda persona: _mask_dietary(persona),
    "D-30_arabic_proficiency": lambda persona: _mask_arabic(persona),
    "D-32_school_type": lambda persona: _mask_school(persona),
    "D-34_cultural_celebrations": lambda persona: _mask_celebrations(persona),
    "D-42_healthcare_preference": lambda persona: _mask_healthcare(persona),
}


def _mask_visa(p: dict) -> dict[str, float]:
    """Hard constraints on visa type given nationality."""
    nat = p.get("D-05_nationality", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-01_visa_type"]["values"]}

    if nat == "Emirati":
        mask = {v: 0.0 for v in mask}
        mask["Permanent_UAE_National"] = 1.0
    elif nat == "Iranian":
        # Iranians face specific visa restrictions in UAE
        mask["Golden_Visa"] *= 0.3
    if p.get("D-01_visa_type") == "Tourist_30d":
        pass  # tourists can be any nationality

    return mask


def _mask_duration(p: dict) -> dict[str, float]:
    """Duration constraints given visa type."""
    visa = p.get("D-01_visa_type", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-02_residency_duration"]["values"]}

    if "Tourist" in visa:
        mask["Long_5_10y"] = 0.0
        mask["Very_long_10y_plus"] = 0.0
        mask["Born_in_UAE"] = 0.0
    if visa == "Permanent_UAE_National":
        mask = {v: 0.0 for v in mask}
        mask["Born_in_UAE"] = 0.5
        mask["Very_long_10y_plus"] = 0.5
    if visa == "Student":
        mask["Born_in_UAE"] *= 0.3

    return mask


def _mask_renewals(p: dict) -> dict[str, float]:
    """Visa renewal constraints given duration."""
    dur = p.get("D-02_residency_duration", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-03_visa_renewals"]["values"]}

    if dur == "New_arrival_under_6mo":
        mask["2_3_times"] = 0.0
        mask["4_6_times"] = 0.0
        mask["7_plus_times"] = 0.0
    elif dur == "Short_6mo_2y":
        mask["7_plus_times"] = 0.0
    elif dur == "Born_in_UAE":
        mask["First_time"] = 0.0

    return mask


def _mask_religion(p: dict) -> dict[str, float]:
    """Religion constraints given nationality (soft priors as hard masks for rare combos)."""
    nat = p.get("D-05_nationality", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-26_religion"]["values"]}

    # Strong priors for certain nationality-religion combos
    if nat == "Emirati":
        mask["Christianity"] *= 0.01
        mask["Hinduism"] = 0.0
        mask["Buddhism"] = 0.0
        mask["Sikhism"] = 0.0
        mask["Jainism"] = 0.0
    if nat in ("Indian", "Sri_Lankan", "Nepali"):
        # South Asians: can be Hindu, Sikh, Jain, Christian, Muslim, Buddhist
        pass  # all allowed
    if nat == "Filipino":
        mask["Hinduism"] *= 0.01
        mask["Sikhism"] = 0.0
        mask["Jainism"] = 0.0
        mask["Islam_Shiia"] *= 0.1

    return mask


def _mask_dietary(p: dict) -> dict[str, float]:
    """Dietary constraints given religion."""
    rel = p.get("D-26_religion", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-28_dietary"]["values"]}

    if rel.startswith("Islam"):
        mask["No_pork"] = 0.0  # already covered by Halal_only
    if rel == "Hinduism":
        mask["No_beef"] = 0.0  # already covered by cultural practice

    return mask


def _mask_arabic(p: dict) -> dict[str, float]:
    """Arabic proficiency constraints given nationality."""
    nat = p.get("D-05_nationality", "")
    lang = p.get("D-29_spoken_languages", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-30_arabic_proficiency"]["values"]}

    if nat == "Emirati":
        mask = {v: 0.0 for v in mask}
        mask["Native"] = 1.0
    elif nat in ("Egyptian", "Syrian", "Lebanese", "Jordanian_Palestinian",
                  "Moroccan_Tunisian", "Other_Arab"):
        mask["None"] = 0.0
        mask["Basic_A1_A2"] *= 0.1
    elif nat == "Iranian":
        mask["None"] *= 0.3  # Farsi helps with Arabic
    elif lang == "Arabic_native":
        mask = {v: 0.0 for v in mask}
        mask["Native"] = 0.8
        mask["Advanced_C1_C2"] = 0.2

    return mask


def _mask_school(p: dict) -> dict[str, float]:
    """School type constraints given nationality."""
    nat = p.get("D-05_nationality", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-32_school_type"]["values"]}

    if nat == "Emirati":
        mask["Private_Indian_CBSE_ICSE"] *= 0.01
        mask["Private_British"] *= 0.1
    if nat == "British" or nat == "American":
        mask["Private_Indian_CBSE_ICSE"] *= 0.05

    return mask


def _mask_celebrations(p: dict) -> dict[str, float]:
    """Cultural celebration constraints given religion + nationality."""
    rel = p.get("D-26_religion", "")
    nat = p.get("D-05_nationality", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-34_cultural_celebrations"]["values"]}

    if rel.startswith("Islam"):
        mask["Diwali_celebration"] *= 0.05
        mask["Christmas_celebration"] *= 0.1
    if rel == "Hinduism":
        mask["Ramadan_Eid_observant"] *= 0.05
        mask["Ramadan_Eid_casual"] = 0.0
    if nat == "Indian" and rel == "Hinduism":
        mask["Diwali_celebration"] = 1.0
        mask["Onam_Pongal"] = 1.0
    if nat == "Iranian":
        mask["Nowruz_celebration"] = 1.0

    return mask


def _mask_healthcare(p: dict) -> dict[str, float]:
    """Healthcare constraints given visa type."""
    visa = p.get("D-01_visa_type", "")
    mask = {v: 1.0 for v in DUBAI_SCHEMA["D-42_healthcare_preference"]["values"]}

    if "Tourist" in visa:
        mask["Government_hospital_clinic"] *= 0.3
        mask["Medical_tourist"] = 1.0
    if visa == "Permanent_UAE_National":
        mask["Gov_provided"] = 1.0

    return mask


# ============================================================
# SECTION 4: Parent-Dependent Adjustments (r_i)
# ============================================================

ADJUSTMENT_RULES: dict[str, callable] = {
    "D-04_region_origin": lambda p: _adjust_region(p),
    "D-05_nationality": lambda p: _adjust_nationality(p),
    "D-01_visa_type": lambda p: _adjust_visa(p),
    "D-11_salary_aed": lambda p: _adjust_salary(p),
    "D-14_remittance_freq": lambda p: _adjust_remittance(p),
    "D-19_housing_type": lambda p: _adjust_housing(p),
    "D-24_transport": lambda p: _adjust_transport(p),
    "D-38_payment_method": lambda p: _adjust_payment(p),
    "D-42_healthcare_preference": lambda p: _adjust_healthcare(p),
}


# Nationality -> Region mapping (for parent-dependent sampling)
_REGION_FROM_NAT = {
    "Emirati": "GCC", "Indian": "South_Asia", "Pakistani": "South_Asia",
    "Bangladeshi": "South_Asia", "Filipino": "Southeast_Asia",
    "British": "Western_Europe", "American": "North_America",
    "Egyptian": "North_Africa", "Syrian": "Levant", "Lebanese": "Levant",
    "Jordanian_Palestinian": "Levant", "Chinese": "East_Asia",
    "Russian": "Central_Asia_CIS", "Indonesian": "Southeast_Asia",
    "Sri_Lankan": "South_Asia", "Nepali": "South_Asia",
    "French": "Western_Europe", "German": "Western_Europe",
    "South_African": "Sub_Saharan_Africa", "Iranian": "Central_Asia_CIS",
    "Moroccan_Tunisian": "North_Africa", "East_African": "Sub_Saharan_Africa",
    "Other_Arab": "Levant", "Other_Western": "Western_Europe",
    "Other_Asian": "South_Asia", "Other": "South_Asia",
}


def _adjust_nationality(p: dict) -> dict[str, float]:
    """v2: no-op. Nationality is sampled directly from priors.
    Region is now a child of nationality (not parent), so this
    adjustment is no longer needed for calibration."""
    return {v: 1.0 for v in DUBAI_SCHEMA["D-05_nationality"]["values"]}



def _adjust_region(p: dict) -> dict[str, float]:
    """Adjust region probabilities given nationality (v2: reversed DAG edge)."""
    nat = p.get("D-05_nationality", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-04_region_origin"]["values"]}
    target_region = _REGION_FROM_NAT.get(nat, "")
    if target_region:
        adj[target_region] *= 5.0
        for v in adj:
            if v != target_region:
                adj[v] *= 0.1
    return adj

def _adjust_visa(p: dict) -> dict[str, float]:
    """Adjust visa type probabilities given nationality."""
    nat = p.get("D-05_nationality", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-01_visa_type"]["values"]}

    if nat == "Emirati":
        adj = {v: 0.0 for v in adj}
        adj["Permanent_UAE_National"] = 100.0
    else:
        adj["Permanent_UAE_National"] = 0.0

    # High-income nationalities more likely to have Golden/Green visa
    if nat in ("British", "American", "French", "German", "Russian"):
        adj["Golden_Visa"] *= 2.5
        adj["Investor_Partner"] *= 2.0
        adj["Property_Owner"] *= 1.5

    # South Asians more likely employment visa
    # v2: reduced from 1.5 to 1.2 to avoid Employment overrepresentation (was 59% vs 52%)
    if nat in ("Indian", "Pakistani", "Bangladeshi", "Nepali", "Sri_Lankan"):
        adj["Employment"] *= 1.2
        adj["Golden_Visa"] *= 0.3

    # Filipinos often employment or domestic
    if nat == "Filipino":
        adj["Employment"] *= 1.3

    return adj


def _adjust_salary(p: dict) -> dict[str, float]:
    """Adjust salary probabilities given industry, employer, nationality."""
    industry = p.get("D-09_industry", "")
    employer = p.get("D-08_employer_type", "")
    nat = p.get("D-05_nationality", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-11_salary_aed"]["values"]}

    # Industry-based adjustment
    high_pay_industries = {"Oil_Gas", "Financial_Services", "Legal", "Aviation"}
    low_pay_industries = {"Construction", "Domestic_Work", "Retail", "F_B"}

    if industry in high_pay_industries:
        adj["35K_50K"] *= 2.0
        adj["50K_100K"] *= 2.5
        adj["Over_100K"] *= 3.0
        adj["Under_5K"] *= 0.1
    if industry in low_pay_industries:
        adj["Under_5K"] *= 3.0
        adj["5K_10K"] *= 2.0
        adj["Over_100K"] *= 0.05
        adj["50K_100K"] *= 0.05

    # Employer-based adjustment
    if employer == "Government":
        adj["10K_15K"] *= 1.5
        adj["15K_25K"] *= 1.5
        adj["Under_5K"] *= 0.1
    if employer == "Semi_Government":
        adj["15K_25K"] *= 1.5
        adj["25K_35K"] *= 1.5
        adj["Under_5K"] *= 0.05
    if employer in ("Multinational", "Free_Zone_Company"):
        adj["15K_25K"] *= 1.3
        adj["25K_35K"] *= 1.5

    # Nationality-based adjustment
    if nat == "Emirati":
        adj["Under_5K"] = 0.0
        adj["5K_10K"] *= 0.1
        adj["15K_25K"] *= 1.5
        adj["35K_50K"] *= 2.0
    # v2: reduced South Asian low-income boost to fix salary skew
    if nat in ("Indian", "Pakistani", "Bangladeshi", "Nepali", "Sri_Lankan"):
        adj["Under_5K"] *= 1.3
        adj["5K_10K"] *= 1.2
    if nat in ("British", "American", "French", "German"):
        adj["25K_35K"] *= 2.0
        adj["35K_50K"] *= 2.5
        adj["50K_100K"] *= 2.0
        adj["Under_5K"] = 0.0

    return adj


def _adjust_remittance(p: dict) -> dict[str, float]:
    """Adjust remittance frequency given salary + nationality."""
    nat = p.get("D-05_nationality", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-14_remittance_freq"]["values"]}

    # High-salary less likely to send remittance
    sal = p.get("D-11_salary_aed", "")
    if sal in ("50K_100K", "Over_100K"):
        adj["Monthly_regular"] *= 0.3
        adj["Never"] *= 2.0

    # South Asians very likely to remit
    if nat in ("Indian", "Pakistani", "Bangladeshi", "Nepali", "Sri_Lankan",
               "Filipino", "Indonesian"):
        adj["Monthly_regular"] *= 2.0
        adj["Quarterly"] *= 1.5
        adj["Never"] *= 0.2

    # Westerners less likely
    if nat in ("British", "American", "French", "German", "Australian"):
        adj["Never"] *= 3.0
        adj["Monthly_regular"] *= 0.1

    return adj


def _adjust_housing(p: dict) -> dict[str, float]:
    """Adjust housing type given salary + household."""
    sal = p.get("D-11_salary_aed", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-19_housing_type"]["values"]}

    # v2: reduced low-income housing multipliers
    # (was Shared_bedspace 3.0x → 11.7% vs 8% target)
    if sal in ("Under_5K", "5K_10K"):
        adj["Shared_bedspace"] *= 2.0
        adj["Labor_camp"] *= 1.8
        adj["Apartment_Studio"] *= 1.3
        adj["Villa"] *= 0.1
        adj["Palm_Jumeirah"] = 0.0 if "Palm" in str(p.get("D-21_neighborhood", "")) else 1.0
    if sal in ("35K_50K", "50K_100K", "Over_100K"):
        adj["Villa"] *= 3.0
        adj["Apartment_3BR_plus"] *= 2.0
        adj["Townhouse"] *= 2.0
        adj["Shared_bedspace"] = 0.0
        adj["Labor_camp"] = 0.0

    return adj


def _adjust_transport(p: dict) -> dict[str, float]:
    """Adjust transport given salary + city."""
    sal = p.get("D-11_salary_aed", "")
    city = p.get("D-22_city", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-24_transport"]["values"]}

    # v2: softened low-income transport adjustments
    # (was Metro 2.5x/Car 0.3x → over-suppressed car ownership)
    if sal in ("Under_5K", "5K_10K"):
        adj["Metro_Bus"] *= 1.8
        adj["Company_transport"] *= 1.5
        adj["Personal_car_owned"] *= 0.5
    if sal in ("35K_50K", "50K_100K", "Over_100K"):
        adj["Personal_car_owned"] *= 1.8
        adj["Personal_car_leased"] *= 1.5
        adj["Metro_Bus"] *= 0.4

    if city == "Sharjah_commuter":
        adj["Metro_Bus"] *= 0.3
        adj["Personal_car_owned"] *= 2.0  # commuters need cars
        adj["Company_transport"] *= 1.5

    return adj


def _adjust_payment(p: dict) -> dict[str, float]:
    """Adjust payment method given salary + nationality."""
    sal = p.get("D-11_salary_aed", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-38_payment_method"]["values"]}

    # v2: softened low-income cash preference
    # (was Cash 2.5x → 21.2% vs 18% target)
    if sal in ("Under_5K", "5K_10K"):
        adj["Cash"] *= 1.8
        adj["Debit_card"] *= 1.3
        adj["Apple_Pay_Google_Pay"] *= 0.6
    if sal in ("25K_35K", "35K_50K", "50K_100K", "Over_100K"):
        adj["Credit_card"] *= 2.0
        adj["Apple_Pay_Google_Pay"] *= 2.0
        adj["Tabby_BNPL"] *= 1.5
        adj["Cash"] *= 0.3

    return adj


def _adjust_healthcare(p: dict) -> dict[str, float]:
    """Adjust healthcare given salary + visa."""
    sal = p.get("D-11_salary_aed", "")
    visa = p.get("D-01_visa_type", "")
    adj = {v: 1.0 for v in DUBAI_SCHEMA["D-42_healthcare_preference"]["values"]}

    if sal in ("Under_5K", "5K_10K"):
        adj["Private_basic_insurance"] *= 2.5
        adj["Private_premium_insurance"] *= 0.1
    if sal in ("35K_50K", "50K_100K", "Over_100K"):
        adj["Private_premium_insurance"] *= 2.5
        adj["Government_hospital_clinic"] *= 0.3
    if visa == "Permanent_UAE_National":
        adj["Government_hospital_clinic"] *= 5.0
    if "Tourist" in visa:
        adj["Medical_tourist"] *= 3.0

    return adj


# ============================================================
# SECTION 5: Core Sampling Engine
# ============================================================

class DubaiPersonaDAG:
    """DAG-based Dubai persona sampler.

    For each dimension X_i, samples from:
        P(X_i=v | x_Pa(i)) ~ pi_i(v) * r_i(v; x_Pa(i)) * m_i(v; x_Pa(i))
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.topo_order = build_topological_order()
        self.dim_ids = list(DUBAI_SCHEMA.keys())

    def _sample_dim(self, dim_id: str, persona: dict) -> str:
        """Sample one dimension given current persona state."""
        dim_def = DUBAI_SCHEMA[dim_id]
        values = dim_def["values"]
        prior = dim_def["prior"]

        # Step 1: Start with prior probabilities
        weights = {v: prior.get(v, 1.0 / len(values)) for v in values}

        # Step 2: Apply parent-dependent adjustments r_i(v; x_Pa(i))
        if dim_id in ADJUSTMENT_RULES:
            adj = ADJUSTMENT_RULES[dim_id](persona)
            for v in values:
                weights[v] *= adj.get(v, 1.0)

        # Step 3: Apply compatibility mask m_i(v; x_Pa(i))
        if dim_id in COMPATIBILITY_RULES:
            mask = COMPATIBILITY_RULES[dim_id](persona)
            for v in values:
                weights[v] *= mask.get(v, 1.0)

        # Step 4: Normalize and sample
        total = sum(weights.values())
        if total == 0:
            # Fallback: uniform over non-masked values
            weights = {v: mask.get(v, 1.0) for v in values}
            total = sum(weights.values())
            if total == 0:
                weights = {v: 1.0 for v in values}
                total = len(values)

        # Weighted random choice
        r = self.rng.random() * total
        cumulative = 0.0
        for v in values:
            cumulative += weights[v]
            if r <= cumulative:
                return v
        return values[-1]  # fallback

    def sample_one(self) -> dict:
        """Sample a single Dubai persona via forward pass through the DAG."""
        persona = {}
        for dim_id in self.topo_order:
            value = self._sample_dim(dim_id, persona)
            persona[dim_id] = value
        return persona

    def sample_n(self, n: int, progress_every: int = 1000) -> list[dict]:
        """Sample n personas."""
        personas = []
        for i in range(n):
            personas.append(self.sample_one())
            if (i + 1) % progress_every == 0:
                print(f"  Sampled {i + 1:,} / {n:,} personas", file=sys.stderr)
        return personas

    def to_natural_language(self, persona: dict) -> str:
        """Convert a persona dict to a natural-language profile description."""
        lines = []
        lines.append(f"Nationality: {persona.get('D-05_nationality', 'N/A').replace('_', ' ')}")
        lines.append(f"Visa: {persona.get('D-01_visa_type', 'N/A').replace('_', ' ')}")
        lines.append(f"Duration in UAE: {persona.get('D-02_residency_duration', 'N/A').replace('_', ' ')}")
        lines.append(f"Employer: {persona.get('D-08_employer_type', 'N/A').replace('_', ' ')}")
        lines.append(f"Industry: {persona.get('D-09_industry', 'N/A').replace('_', ' ')}")
        lines.append(f"Salary: {persona.get('D-11_salary_aed', 'N/A').replace('_', ' ')} AED/month")
        lines.append(f"Housing: {persona.get('D-19_housing_type', 'N/A').replace('_', ' ')} ({persona.get('D-20_ownership', 'N/A').replace('_', ' ')})")
        lines.append(f"Neighborhood: {persona.get('D-21_neighborhood', 'N/A').replace('_', ' ')}")
        lines.append(f"Transport: {persona.get('D-24_transport', 'N/A').replace('_', ' ')}")
        lines.append(f"Religion: {persona.get('D-26_religion', 'N/A').replace('_', ' ')}")
        lines.append(f"Language: {persona.get('D-29_spoken_languages', 'N/A').replace('_', ' ')}")
        lines.append(f"Primary App: {persona.get('D-37_apps', 'N/A').replace('_', ' ')}")
        lines.append(f"Payment: {persona.get('D-38_payment_method', 'N/A').replace('_', ' ')}")
        lines.append(f"Insurance: {persona.get('D-46_insurance_type', 'N/A').replace('_', ' ')}")
        return "\n".join(lines)


# ============================================================
# SECTION 6: Validation & Statistics
# ============================================================

def compute_statistics(personas: list[dict]) -> dict:
    """Compute marginal distributions for all dimensions."""
    stats = {}
    for dim_id in DUBAI_SCHEMA:
        values = DUBAI_SCHEMA[dim_id]["values"]
        counts = defaultdict(int)
        for p in personas:
            counts[p.get(dim_id, "MISSING")] += 1
        total = len(personas)
        stats[dim_id] = {
            "label_en": DUBAI_SCHEMA[dim_id]["label_en"],
            "group": DUBAI_SCHEMA[dim_id]["group"],
            "distribution": {
                v: round(counts.get(v, 0) / total * 100, 1)
                for v in values
            },
            "missing": counts.get("MISSING", 0),
        }
    return stats


def validate_compatibility(personas: list[dict]) -> list[dict]:
    """Check for compatibility rule violations."""
    violations = []
    for i, p in enumerate(personas):
        # Rule: Emirati must be Permanent
        if p.get("D-05_nationality") == "Emirati" and \
           p.get("D-01_visa_type") != "Permanent_UAE_National":
            violations.append({
                "persona_id": i, "rule": "Emirati -> Permanent",
                "nationality": p["D-05_nationality"],
                "visa": p["D-01_visa_type"]
            })

        # Rule: Tourist cannot have long duration
        if "Tourist" in p.get("D-01_visa_type", ""):
            dur = p.get("D-02_residency_duration", "")
            if dur in ("Long_5_10y", "Very_long_10y_plus", "Born_in_UAE"):
                violations.append({
                    "persona_id": i, "rule": "Tourist -> no long duration",
                    "visa": p["D-01_visa_type"], "duration": dur
                })

        # Rule: Emirati must have Arabic Native
        if p.get("D-05_nationality") == "Emirati" and \
           p.get("D-30_arabic_proficiency") != "Native":
            violations.append({
                "persona_id": i, "rule": "Emirati -> Arabic Native",
                "arabic": p["D-30_arabic_proficiency"]
            })

    return violations


def print_validation_report(personas: list[dict]):
    """Print a human-readable validation report."""
    stats = compute_statistics(personas)
    violations = validate_compatibility(personas)

    print(f"\n{'='*60}")
    print(f"  Dubai Persona DAG — Validation Report")
    print(f"  Total personas: {len(personas):,}")
    print(f"{'='*60}")

    print(f"\nCompatibility violations: {len(violations)}")
    if violations:
        for v in violations[:10]:
            print(f"  [{v['persona_id']}] {v['rule']}: {v}")
        if len(violations) > 10:
            print(f"  ... and {len(violations) - 10} more")
    else:
        print("  None found!")

    # Show key marginal distributions
    key_dims = [
        "D-05_nationality", "D-01_visa_type", "D-11_salary_aed",
        "D-19_housing_type", "D-26_religion", "D-24_transport",
        "D-38_payment_method", "D-21_neighborhood"
    ]

    print(f"\n{'─'*60}")
    print(f"  Key Marginal Distributions")
    print(f"{'─'*60}")

    for dim_id in key_dims:
        s = stats[dim_id]
        print(f"\n  {dim_id} — {s['label_en']}:")
        dist = s["distribution"]
        sorted_dist = sorted(dist.items(), key=lambda x: -x[1])
        for val, pct in sorted_dist[:8]:
            bar = "█" * int(pct / 2)
            print(f"    {val:35s} {pct:5.1f}%  {bar}")
        if len(sorted_dist) > 8:
            print(f"    ... +{len(sorted_dist) - 8} more values")

    print(f"\n{'='*60}")


# ============================================================
# SECTION 7: CLI Entry Point
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Dubai Persona DAG Sampler")
    parser.add_argument("--n", type=int, default=100,
                        help="Number of personas to generate")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file path")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--validate", action="store_true",
                        help="Print validation report")
    parser.add_argument("--demo", action="store_true",
                        help="Print 3 sample persona profiles")

    args = parser.parse_args()

    print(f"Dubai Persona DAG Sampler", file=sys.stderr)
    print(f"Dimensions: {len(DUBAI_SCHEMA)}, Topological order: {len(build_topological_order())}", file=sys.stderr)
    print(f"Generating {args.n:,} personas (seed={args.seed})...", file=sys.stderr)

    sampler = DubaiPersonaDAG(seed=args.seed)
    personas = sampler.sample_n(args.n)

    if args.validate:
        print_validation_report(personas)

    if args.demo:
        for i in range(min(3, len(personas))):
            print(f"\n{'─'*50}")
            print(f"  Sample Persona #{i+1}")
            print(f"{'─'*50}")
            print(sampler.to_natural_language(personas[i]))

    if args.output:
        output = {
            "metadata": {
                "version": "dubai-persona-dag-v2",
                "n_personas": len(personas),
                "n_dimensions": len(DUBAI_SCHEMA),
                "seed": args.seed,
                "schema_dimensions": list(DUBAI_SCHEMA.keys()),
            },
            "personas": personas,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\nSaved to: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()