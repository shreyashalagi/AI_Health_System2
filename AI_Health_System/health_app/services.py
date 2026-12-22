import json
import os
import pickle
from urllib.parse import quote_plus

import pandas as pd
import requests
from django.conf import settings

_ML_MODEL = None
_ML_MODEL_MODE = 'Local Model'

_BASELINE_TRAINING_DATA = {
    'fever': [0, 1, 0, 1, 1],
    'cough': [0, 0, 0, 1, 1],
    'fatigue': [0, 1, 1, 1, 1],
    'high_bp': [0, 0, 1, 0, 0],
    'sugar': [0, 1, 0, 0, 0],
    'result': ['Healthy', 'Diabetes', 'Hypertension', 'Flu', 'Malaria'],
}

FEATURE_KEYWORDS = {
    'fever': ('fever', 'temperature', 'chills', 'pyrexia'),
    'cough': ('cough', 'cold', 'throat', 'sneeze', 'congestion'),
    'fatigue': ('fatigue', 'tired', 'weak', 'exhaust', 'lethargy'),
    'high_bp': ('high bp', 'bp', 'blood pressure', 'hypertension', 'dizzy'),
    'sugar': ('sugar', 'diabetes', 'glucose', 'thirst', 'frequent urination'),
}

CONDITION_PROFILES = {
    'Flu': {
        'condition': 'Influenza / Viral Respiratory Infection',
        'summary': 'Upper respiratory viral pattern consistent with seasonal flu or common viral fever.',
        'remedies': [
            'Rest adequately and stay warm.',
            'Drink warm water, clear broths, or oral rehydration fluids.',
            'Use saline nasal spray or steam inhalation for congestion.',
        ],
        'precautions': [
            'Monitor temperature every 4-6 hours.',
            'Seek medical care if fever exceeds 103°F (39.4°C), lasts >3 days, or breathing becomes difficult.',
        ],
    },
    'Malaria': {
        'condition': 'Febrile Illness Screen (Flu / Malaria Overlap)',
        'summary': 'Combined fever, cough, and fatigue overlap across viral infections and vector-borne fevers.',
        'remedies': [
            'Maintain strict hydration with electrolyte solutions.',
            'Keep a log of fever spikes and chills timing.',
        ],
        'precautions': [
            'Do not self-medicate with antibiotics or antimalarials without testing.',
            'Request a CBC and malaria antigen / smear test promptly if chills or cyclical fever occur.',
        ],
    },
    'Hypertension': {
        'condition': 'Elevated Blood Pressure / Hypertension Risk',
        'summary': 'Reported blood pressure or dizziness indicators warrant cardiovascular monitoring.',
        'remedies': [
            'Sit quietly for 5 minutes and measure blood pressure in both arms if a cuff is available.',
            'Reduce dietary sodium, caffeine, and acute stressors.',
        ],
        'precautions': [
            'Seek emergency care immediately if BP >= 180/120 mmHg or paired with chest pain, vision loss, or numbness.',
        ],
    },
    'Diabetes': {
        'condition': 'Glycemic / Diabetes Risk Indicators',
        'summary': 'Blood sugar, thirst, or metabolic fatigue indicators suggest checking glycemic levels.',
        'remedies': [
            'Stay hydrated with plain water and avoid sugary beverages.',
            'Eat balanced, high-fiber meals and avoid skipping meals.',
        ],
        'precautions': [
            'Schedule fasting blood glucose and HbA1c lab testing.',
            'Seek urgent care if experiencing confusion, fruity breath, or persistent vomiting.',
        ],
    },
    'Healthy': {
        'condition': 'Low Risk / General Wellness',
        'summary': 'No high-risk clinical flags matched in the baseline classifier.',
        'remedies': [
            'Maintain regular hydration, sleep (7-9 hrs), and balanced meals.',
        ],
        'precautions': [
            'Consult a doctor if new or worsening symptoms develop.',
        ],
    },
    'headache': {
        'condition': 'Tension / Dehydration Headache',
        'summary': 'Common headache pattern often linked to dehydration, eye strain, or stress.',
        'remedies': [
            'Drink 1-2 glasses of water and rest in a quiet, dimly lit room.',
            'Apply a cool compress to the forehead or warm compress to neck muscles.',
        ],
        'precautions': [
            'Seek emergency help for sudden "thunderclap" headache, stiff neck, fever, or neurological changes.',
        ],
    },
    'stomach': {
        'condition': 'Gastric / Digestive Discomfort',
        'summary': 'Mild gastrointestinal irritation, acidity, or transient indigestion.',
        'remedies': [
            'Sip water or oral rehydration solution slowly.',
            'Stick to bland foods (toast, rice, bananas) and avoid spicy or oily meals.',
        ],
        'precautions': [
            'Seek medical care for severe localized abdominal pain, persistent vomiting, blood in stool, or high fever.',
        ],
    },
    'skin': {
        'condition': 'Localized Skin Irritation / Allergic Reaction',
        'summary': 'Surface dermal sensitivity, contact dermatitis, or mild allergic response.',
        'remedies': [
            'Apply a clean, cool damp compress and avoid scratching.',
            'Wash gently with mild, fragrance-free soap and lukewarm water.',
        ],
        'precautions': [
            'Call emergency services immediately if hives spread rapidly or involve lip/tongue swelling or breathing trouble.',
        ],
    },
    'default': {
        'condition': 'General Symptom Evaluation',
        'summary': 'General self-care guidance while monitoring symptom progression.',
        'remedies': [
            'Prioritize rest and adequate fluid intake.',
            'Track symptom onset, duration, and triggers to share with a clinician.',
        ],
        'precautions': [
            'Consult a licensed healthcare professional if symptoms worsen, persist, or interfere with daily activity.',
        ],
    },
}

SOURCE_METADATA = {
    'ml_model': 'Local ML Model (Random Forest)',
    'chatgpt': 'ChatGPT (OpenAI)',
    'perplexity': 'Perplexity (Sonar)',
    'google_search': 'Google Search',
    'claude': 'Claude (Anthropic)',
}


def _train_fallback_ml_model():
    """Train the baseline RandomForest classifier in memory if model.pkl cannot be loaded."""
    from sklearn.ensemble import RandomForestClassifier

    df = pd.DataFrame(_BASELINE_TRAINING_DATA)
    return RandomForestClassifier(random_state=42).fit(df.drop('result', axis=1), df['result'])


def _get_ml_model():
    """Load and cache the trained RandomForest classifier, rebuilding in memory on version mismatch."""
    global _ML_MODEL, _ML_MODEL_MODE
    if _ML_MODEL is None:
        model_path = settings.BASE_DIR / 'model' / 'model.pkl'
        if model_path.exists():
            try:
                with open(model_path, 'rb') as f:
                    _ML_MODEL = pickle.load(f)
                    _ML_MODEL_MODE = 'Local Model'
            except Exception:
                _ML_MODEL = None

        if _ML_MODEL is None:
            try:
                _ML_MODEL = _train_fallback_ml_model()
                _ML_MODEL_MODE = 'Local Model (Rebuilt)'
            except Exception:
                _ML_MODEL = None
    return _ML_MODEL


SOURCE_FALLBACK_LENSES = {
    'Flu': {
        'chatgpt': {
            'condition': 'Possible Viral Flu / Upper Respiratory Illness',
            'summary': 'Practical home-care triage for acute respiratory symptoms. Track fever duration, cough type, and body aches.',
            'remedies': [
                'Rest in a ventilated room and increase warm fluids (water, soup, herbal tea).',
                'Use saline drops or warm steam inhalation to ease nasal or throat irritation.',
                'Prepare notes on symptom start day and highest temperature before a clinic visit.',
            ],
            'precautions': [
                'Avoid close contact with vulnerable family members and wear a mask if coughing.',
                'See a clinician if fever lasts over 3 days or exceeds 103°F (39.4°C).',
            ],
        },
        'perplexity': {
            'condition': 'Viral Respiratory Differential (Flu / Common Cold)',
            'summary': 'Clinical evidence review highlights overlapping presentations between influenza, common viral colds, and secondary bacterial infections.',
            'remedies': [
                'Compare sudden-onset fever and body aches (typical of flu) vs gradual congestion (cold).',
                'Maintain electrolyte balance and monitor oxygen comfort during rest.',
            ],
            'precautions': [
                'Clinicians may recommend rapid flu or respiratory panel testing in higher-risk patients.',
                'Escalate promptly for shortness of breath, chest pain, or worsening cough after initial improvement.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Flu vs Cold Guidance',
            'summary': 'Curated medical search links covering seasonal influenza, symptom duration, and evidence-based home care.',
            'remedies': [
                'Search guidelines from NIH MedlinePlus, Mayo Clinic, and NHS for age-specific fever care.',
                'Verify OTC medicine active ingredients to avoid accidental duplicate dosing.',
            ],
            'precautions': [
                'Prefer verified public-health sources over unmoderated forums for treatment decisions.',
                'Seek urgent evaluation for persistent high fever, confusion, or difficulty breathing.',
            ],
        },
        'claude': {
            'condition': 'Respiratory Safety Screen & Red-Flag Review',
            'summary': 'Safety-first summary focusing on warning signs, recovery pacing, and when to seek prompt medical care.',
            'remedies': [
                'Pace daily activity to avoid dehydration and post-viral exhaustion.',
                'Note any asthma, heart conditions, or pregnancy when speaking with a doctor.',
            ],
            'precautions': [
                'Emergency warning signs: bluish lips, severe chest tightness, dizziness, or inability to keep fluids down.',
                'Do not start leftover antibiotics without a confirmed bacterial diagnosis.',
            ],
        },
    },
    'Malaria': {
        'chatgpt': {
            'condition': 'Febrile Illness Home Triage (Monitor Spikes)',
            'summary': 'Step-by-step guidance while monitoring fever. Note chills, sweating episodes, travel history, and mosquito exposure.',
            'remedies': [
                'Keep a written 4-hour log of temperature, chills, and fluid intake.',
                'Drink oral rehydration solution (ORS) frequently in small sips.',
            ],
            'precautions': [
                'Arrange prompt medical testing rather than guessing the cause of persistent fever.',
                'Seek urgent care for repeated vomiting, extreme drowsiness, or yellowing of eyes.',
            ],
        },
        'perplexity': {
            'condition': 'Differential Screen: Viral Fever / Malaria / Dengue',
            'summary': 'Evidence-based review emphasizes that undifferentiated fever requires lab confirmation to separate viral from vector-borne illness.',
            'remedies': [
                'Ask a physician about CBC (platelet count), malaria RDT/smear, or dengue panels if locally prevalent.',
                'Record timing pattern of fever spikes (continuous vs cyclical with rigors).',
            ],
            'precautions': [
                'Avoid self-prescribing antimalarials or antibiotics before diagnostic testing.',
                'Seek immediate care for bleeding gums/nose, severe abdominal pain, or breathlessness.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Undifferentiated Fever Care',
            'summary': 'Explore trusted medical pages on fever causes, diagnostic blood tests, and safe hydration.',
            'remedies': [
                'Review fever threshold guidance and safe cooling measures on MedlinePlus or NHS.',
                'Check local public-health advisories for seasonal vector-borne infections.',
            ],
            'precautions': [
                'Use trusted institutional links to check red flags before delaying medical evaluation.',
                'Get checked urgently if fever persists beyond 48 hours without clear cause.',
            ],
        },
        'claude': {
            'condition': 'Fever Safety Checklist & Escalation Guide',
            'summary': 'Structured safety review prioritizing safe medication use, hydration tracking, and early clinical escalation.',
            'remedies': [
                'Wear light breathable clothing and rest in a cool, comfortable room.',
                'Share recent travel, medications, and allergy history at your clinic visit.',
            ],
            'precautions': [
                'Seek emergency evaluation for stiff neck, rash, confusion, seizures, or BP drop.',
                'Never exceed recommended paracetamol/acetaminophen dosing intervals.',
            ],
        },
    },
    'Hypertension': {
        'chatgpt': {
            'condition': 'Blood Pressure Check-In & Lifestyle Triage',
            'summary': 'Practical guidance for reading blood pressure accurately and noting triggers like stress, salt, or missed doses.',
            'remedies': [
                'Rest seated with back supported for 5 minutes before checking BP twice, 1 minute apart.',
                'Limit salty snacks, caffeine, and alcohol while logging morning/evening readings.',
            ],
            'precautions': [
                'Bring your BP log to a doctor if readings repeatedly stay >= 140/90 mmHg.',
                'Do not stop prescribed BP medication abruptly without clinician direction.',
            ],
        },
        'perplexity': {
            'condition': 'Cardiovascular Context: Elevated BP Assessment',
            'summary': 'Evidence-based clinical guidance highlights repeating measurements with proper cuff fit to distinguish transient spikes from hypertension.',
            'remedies': [
                'Verify cuff size and keep arm supported at heart level during readings.',
                'Review family history, sleep quality, and pain/anxiety factors with a clinician.',
            ],
            'precautions': [
                'Guidelines advise ambulatory or home BP monitoring before diagnosing chronic hypertension.',
                'Seek immediate care for BP >= 180/120 mmHg accompanied by chest pain or neurological signs.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Blood Pressure Ranges & Care',
            'summary': 'Direct links to validated BP category charts, DASH diet guidance, and warning-symptom checklists.',
            'remedies': [
                'Compare your numbers against AHA/NIH blood pressure categories via MedlinePlus.',
                'Read Mayo Clinic guidance on low-sodium dietary swaps and daily walking.',
            ],
            'precautions': [
                'Cross-check readings with a calibrated cuff at a pharmacy or clinic.',
                'Treat sudden vision changes, slurred speech, or arm weakness as an emergency.',
            ],
        },
        'claude': {
            'condition': 'Hypertensive Risk & Red-Flag Safety Review',
            'summary': 'Safety-focused perspective distinguishing routine elevated readings from urgent hypertensive warning signs.',
            'remedies': [
                'Practice slow breathing (4-second inhale, 6-second exhale) when stressed before rechecking.',
                'Track any new headache, dizziness, or medication side effects.',
            ],
            'precautions': [
                'Call emergency services right away for BP >= 180/120 mmHg with chest pain, shortness of breath, or numbness.',
                'Avoid NSAIDs (like ibuprofen) regularly if you have elevated blood pressure without asking a doctor.',
            ],
        },
    },
    'Diabetes': {
        'chatgpt': {
            'condition': 'Blood Sugar Check-In & Routine Triage',
            'summary': 'Everyday self-care triage focused on thirst, fatigue, meal timing, and preparing for blood glucose testing.',
            'remedies': [
                'Drink plain water consistently and cut back on sweetened drinks or refined snacks.',
                'Pair complex carbs with protein/fiber and keep regular meal times.',
            ],
            'precautions': [
                'Track excessive thirst, frequent urination, or unexplained weight loss for your doctor.',
                'Seek prompt care if experiencing nausea, abdominal pain, or unusual drowsiness.',
            ],
        },
        'perplexity': {
            'condition': 'Metabolic Evidence Review: Glycemic Screening',
            'summary': 'Clinical literature supports fasting plasma glucose and HbA1c testing to evaluate suspected glycemic imbalance.',
            'remedies': [
                'Prepare to discuss family history, BMI/activity level, and duration of symptoms.',
                'Standard lab options include fasting glucose (8–12 hr fast) and 3-month HbA1c.',
            ],
            'precautions': [
                'Single random readings or symptoms alone do not confirm diabetes without lab criteria.',
                'Urgent evaluation is needed for fruity breath, rapid breathing, vomiting, or confusion.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Blood Glucose & HbA1c Guide',
            'summary': 'Curated medical pages explaining normal vs elevated glucose ranges, diet planning, and early screening.',
            'remedies': [
                'Look up HbA1c interpretation tables on MedlinePlus and Mayo Clinic.',
                'Explore balanced plate meal planning and gentle post-meal walking guides.',
            ],
            'precautions': [
                'Rely on accredited medical portals rather than "miracle cure" claims.',
                'Arrange timely lab testing if high sugar symptoms appear repeatedly.',
            ],
        },
        'claude': {
            'condition': 'Glycemic Safety Review & Urgent Red Flags',
            'summary': 'Conservative safety review highlighting ketoacidosis warning signs and safe monitoring steps.',
            'remedies': [
                'Check a glucometer reading promptly if one is already prescribed and available.',
                'Stay well hydrated with water while awaiting medical review.',
            ],
            'precautions': [
                'Emergency warning signs: confusion, persistent vomiting, deep/rapid breathing, or sweet-smelling breath.',
                'Do not adjust insulin or prescribed glucose medicines without clinician guidance.',
            ],
        },
    },
    'headache': {
        'chatgpt': {
            'condition': 'Headache Relief Steps & Trigger Triage',
            'summary': 'Practical triage to narrow down dehydration, screen strain, sleep loss, or neck tension.',
            'remedies': [
                'Drink 1–2 glasses of water, dim bright screens, and take a 20-minute quiet break.',
                'Apply a cool cloth to the forehead or gently stretch neck and shoulder muscles.',
            ],
            'precautions': [
                'Note whether headaches are throbbing, one-sided, or linked to skipped meals or caffeine.',
                'Consult a doctor if headaches become frequent, worsen over weeks, or disrupt sleep.',
            ],
        },
        'perplexity': {
            'condition': 'Headache Differential: Tension vs Migraine',
            'summary': 'Clinical guides distinguish band-like tension headaches from migraine (light/sound sensitivity, nausea) and secondary causes.',
            'remedies': [
                'Maintain a brief headache diary (time, severity 1–10, aura, food/sleep triggers).',
                'Review posture, hydration, and regular sleep schedule with your clinician.',
            ],
            'precautions': [
                'Frequent OTC painkiller use (>10–15 days/month) can cause rebound headaches.',
                'Seek urgent evaluation for sudden peak-intensity headache or fever with neck stiffness.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Headache Types & Care',
            'summary': 'Browse authoritative pages comparing tension, sinus, cluster, and migraine headache patterns.',
            'remedies': [
                'Check NHS and Mayo Clinic symptom checkers for trigger-prevention tips.',
                'Search ergonomics and 20-20-20 screen-break habits for eye-strain headaches.',
            ],
            'precautions': [
                'Review warning signs that distinguish routine headaches from urgent neurological symptoms.',
                'Seek prompt care for headache following a head injury.',
            ],
        },
        'claude': {
            'condition': 'Headache Safety Screen (Red-Flag Check)',
            'summary': 'Safety-first screening focused on ruling out urgent neurological warning signs alongside gentle comfort care.',
            'remedies': [
                'Rest in a dark, quiet space and avoid alcohol or heavy caffeine until pain settles.',
                'Track any new vision blurriness, nausea, or medication changes.',
            ],
            'precautions': [
                'Emergency flags: sudden "thunderclap" pain, stiff neck, high fever, weakness, numbness, or speech trouble.',
                'Avoid combining multiple pain relievers with overlapping ingredients.',
            ],
        },
    },
    'stomach': {
        'chatgpt': {
            'condition': 'Digestive Comfort & Hydration Triage',
            'summary': 'Gentle home-care steps for mild acidity, bloating, or upset stomach while tracking food triggers.',
            'remedies': [
                'Take small, frequent sips of water or ORS rather than large gulps.',
                'Try light bland foods (banana, rice, toast, oats) and skip spicy, greasy, or acidic meals.',
            ],
            'precautions': [
                'Record recent meals, pain location, and whether symptoms improve after eating or resting.',
                'See a clinician if discomfort persists beyond 2–3 days.',
            ],
        },
        'perplexity': {
            'condition': 'GI Differential: Gastritis / Indigestion / Bug',
            'summary': 'Evidence-based context separates upper abdominal burning (acidity/gastritis) from acute viral gastroenteritis or foodborne causes.',
            'remedies': [
                'Monitor stool changes, nausea/vomiting frequency, and signs of dehydration (dark urine, dizziness).',
                'Discuss recurring heartburn or meal-triggered pain with a physician.',
            ],
            'precautions': [
                'Diagnostic review is recommended for unexplained weight loss, anemia, or persistent upper GI pain.',
                'Seek urgent care for severe lower-right pain, high fever, or bloody/black stools.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Stomach Pain & Hydration',
            'summary': 'Curated medical references covering digestion care, oral rehydration, and abdominal pain warning signs.',
            'remedies': [
                'Review Mayo Clinic and MedlinePlus guides on bland recovery diets and food safety.',
                'Check NHS guidance on recognizing early dehydration in adults and children.',
            ],
            'precautions': [
                'Consult official health sources when checking safe antacid or anti-nausea options.',
                'Get checked urgently if you cannot keep fluids down for more than 24 hours.',
            ],
        },
        'claude': {
            'condition': 'Abdominal Safety Review & Escalation Guide',
            'summary': 'Conservative safety screen emphasizing dehydration prevention and identifying serious abdominal red flags.',
            'remedies': [
                'Rest upright for 2–3 hours after meals if acidity or reflux is present.',
                'Avoid NSAIDs (ibuprofen, aspirin) on an irritated stomach unless advised by a doctor.',
            ],
            'precautions': [
                'Seek emergency care for rigid/severe pain, persistent vomiting, blood in vomit/stool, or chest pain.',
                'Note pregnancy possibility or recent antibiotic use when speaking with a clinician.',
            ],
        },
    },
    'skin': {
        'chatgpt': {
            'condition': 'Skin Irritation Care & Trigger Check',
            'summary': 'Practical home-care steps to soothe mild redness, itching, or irritation while checking recent exposures.',
            'remedies': [
                'Rinse gently with lukewarm water and fragrance-free cleanser; pat dry without rubbing.',
                'Apply a clean, cool damp compress for 10–15 minutes to reduce itching and avoid scratching.',
            ],
            'precautions': [
                'Note any new soaps, detergents, foods, plants, or medications used in the past 48 hours.',
                'Consult a doctor or pharmacist if the rash spreads, blisters, or lasts more than a few days.',
            ],
        },
        'perplexity': {
            'condition': 'Dermatology Context: Contact vs Allergic Rash',
            'summary': 'Clinical review differentiates irritant/contact dermatitis, hives (urticaria), fungal patches, and infectious rashes.',
            'remedies': [
                'Observe rash pattern (raised welts, scaly rings, blisters, or flat redness) and take a clear photo to track changes.',
                'Use plain, hypoallergenic emollients if skin is dry or mildly flaky.',
            ],
            'precautions': [
                'Avoid applying strong steroid or antibiotic creams without knowing whether a rash is fungal or allergic.',
                'Seek prompt assessment for painful spreading redness, warmth, pus, or fever.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Rash & Allergy Visual Guides',
            'summary': 'Direct links to trusted skin-condition guides covering common allergies, eczema, and contact dermatitis.',
            'remedies': [
                'Compare common rash descriptions using NIH MedlinePlus, Mayo Clinic, and NHS Health A-Z.',
                'Look up fragrance-free bathing and trigger-avoidance checklists.',
            ],
            'precautions': [
                'Photos online cannot replace an in-person skin exam by a clinician.',
                'Check emergency allergy signs (anaphylaxis) if hives appear rapidly.',
            ],
        },
        'claude': {
            'condition': 'Allergy & Skin Safety Red-Flag Review',
            'summary': 'Safety-first checklist distinguishing mild localized skin irritation from urgent allergic or systemic reactions.',
            'remedies': [
                'Wear loose, soft cotton clothing over irritated skin and trim nails to avoid skin breaks.',
                'Monitor whether swelling or itching worsens after eating or taking medicine.',
            ],
            'precautions': [
                'Call emergency services immediately for lip/tongue/throat swelling, trouble breathing, or dizziness.',
                'Seek urgent care for rapidly spreading purple/dark spots, fever, or blistering near eyes/mouth.',
            ],
        },
    },
    'default': {
        'chatgpt': {
            'condition': 'General Symptom Triage & Visit Prep',
            'summary': 'Practical checklist to organize what you are feeling before speaking with a healthcare provider.',
            'remedies': [
                'Write down when symptoms started, severity (1–10), and what makes them better or worse.',
                'Focus on rest, steady hydration, and light balanced meals while monitoring.',
            ],
            'precautions': [
                'List current medications, supplements, and allergies for your clinician.',
                'Seek medical advice if symptoms persist, worsen, or disrupt daily activities.',
            ],
        },
        'perplexity': {
            'condition': 'Clinical Context & Evidence Checklist',
            'summary': 'Broad evidence-based perspective highlighting the value of symptom duration, vitals, and lab context when narrowing causes.',
            'remedies': [
                'Track measurable signs if available (temperature, pulse, blood pressure, or blood sugar).',
                'Compare symptom clusters against trusted clinical references below.',
            ],
            'precautions': [
                'General symptom descriptions can overlap across many benign and serious conditions.',
                'Arrange clinician evaluation for unexplained persistent or escalating symptoms.',
            ],
        },
        'google_search': {
            'condition': 'Reference Lookup: Trusted Symptom Guides',
            'summary': 'Use the curated institutional search links below to read peer-reviewed guidance for your exact symptom wording.',
            'remedies': [
                'Try combining specific details (e.g., location, duration) when searching MedlinePlus or NHS.',
                'Check reputable hospital portals (Mayo Clinic, NIH) before acting on home remedies.',
            ],
            'precautions': [
                'Online search results are educational and not a substitute for diagnosis.',
                'Seek prompt care for sudden severe changes.',
            ],
        },
        'claude': {
            'condition': 'Safety-First Symptom Screening',
            'summary': 'Conservative safety review focusing on cautious self-care and recognizing when to escalate to a clinician.',
            'remedies': [
                'Avoid starting new unprescribed medications or overlapping OTC products.',
                'Prioritize sleep, hydration, and asking a trusted person to check in if you feel unwell.',
            ],
            'precautions': [
                'Call emergency services for chest pain, breathing trouble, fainting, severe bleeding, or confusion.',
                'Schedule a timely doctor visit whenever symptoms are new, severe, or unexplained.',
            ],
        },
    },
}


def _match_clinical_key(symptoms_text: str) -> str:
    """Return the matched clinical profile key for free-text symptoms."""
    text = symptoms_text.lower()
    if any(k in text for k in FEATURE_KEYWORDS['high_bp']):
        return 'Hypertension'
    if any(k in text for k in FEATURE_KEYWORDS['sugar']):
        return 'Diabetes'
    if any(k in text for k in FEATURE_KEYWORDS['fever']) and any(
        k in text for k in FEATURE_KEYWORDS['cough']
    ):
        return 'Flu'
    if any(k in text for k in FEATURE_KEYWORDS['fever']):
        return 'Malaria'
    if any(k in text for k in FEATURE_KEYWORDS['cough']):
        return 'Flu'
    if 'headache' in text or 'migraine' in text:
        return 'headache'
    if 'stomach' in text or 'abdom' in text or 'nausea' in text or 'gastric' in text:
        return 'stomach'
    if 'skin' in text or 'allergy' in text or 'rash' in text or 'itch' in text:
        return 'skin'
    return 'default'


def _match_clinical_profile(symptoms_text: str) -> dict:
    """Match free-text symptoms to the closest structured clinical guidance profile."""
    return CONDITION_PROFILES[_match_clinical_key(symptoms_text)]


def _get_fallback_view(source: str, symptoms_text: str) -> dict:
    """Return a source-specific offline fallback view so each panel offers a distinct angle."""
    key = _match_clinical_key(symptoms_text)
    base = CONDITION_PROFILES[key]
    return SOURCE_FALLBACK_LENSES.get(key, {}).get(source, base)


def _trusted_search_links(symptoms_text: str) -> list[dict]:
    """Build direct medical reference links for a symptom query."""
    q = quote_plus(symptoms_text)
    return [
        {
            'title': f'Google Search: {symptoms_text} causes & remedies',
            'url': f'https://www.google.com/search?q={q}+symptoms+causes+remedies',
        },
        {
            'title': f'MedlinePlus (NIH): {symptoms_text}',
            'url': f'https://medlineplus.gov/search/?query={q}',
        },
        {
            'title': f'Mayo Clinic: {symptoms_text}',
            'url': f'https://www.mayoclinic.org/search/search-results?q={q}',
        },
        {
            'title': f'NHS Health A-Z: {symptoms_text}',
            'url': f'https://www.nhs.uk/search/results?q={q}',
        },
    ]


def _source_reference_links(source: str, symptoms_text: str) -> list[dict]:
    """Return curated, trusted medical reference links tailored to each source."""
    q = quote_plus(symptoms_text)
    if source == 'ml_model':
        return [
            {
                'title': f'PubMed (NCBI): {symptoms_text}',
                'url': f'https://pubmed.ncbi.nlm.nih.gov/?term={q}',
            },
            {
                'title': f'MedlinePlus (NIH): {symptoms_text}',
                'url': f'https://medlineplus.gov/search/?query={q}',
            },
        ]
    if source == 'chatgpt':
        return [
            {
                'title': f'Cleveland Clinic: {symptoms_text}',
                'url': f'https://my.clevelandclinic.org/search?q={q}',
            },
            {
                'title': f'WebMD: {symptoms_text}',
                'url': f'https://www.webmd.com/search/search_results/default.aspx?query={q}',
            },
        ]
    if source == 'claude':
        return [
            {
                'title': f'CDC Health Search: {symptoms_text}',
                'url': f'https://search.cdc.gov/search/?query={q}',
            },
            {
                'title': f'Healthline: {symptoms_text}',
                'url': f'https://www.healthline.com/search?q1={q}',
            },
        ]
    if source == 'perplexity':
        return _trusted_search_links(symptoms_text)[1:]
    return _trusted_search_links(symptoms_text)


def _parse_ai_json(raw_text: str, fallback_profile: dict) -> dict:
    """Parse JSON returned by an LLM or wrap plain text cleanly."""
    cleaned = raw_text.strip()
    if cleaned.startswith('```'):
        cleaned = cleaned.strip('`')
        if cleaned.lower().startswith('json'):
            cleaned = cleaned[4:].strip()
    try:
        data = json.loads(cleaned)
        return {
            'condition': str(data.get('condition') or fallback_profile['condition']),
            'summary': str(data.get('summary') or fallback_profile['summary']),
            'remedies': list(data.get('remedies') or fallback_profile['remedies']),
            'precautions': list(data.get('precautions') or fallback_profile['precautions']),
        }
    except (ValueError, TypeError):
        return {
            'condition': fallback_profile['condition'],
            'summary': raw_text.strip() or fallback_profile['summary'],
            'remedies': fallback_profile['remedies'],
            'precautions': fallback_profile['precautions'],
        }


def query_ml_model(symptoms_text: str) -> dict:
    """Predict condition using the local scikit-learn RandomForest model."""
    global _ML_MODEL, _ML_MODEL_MODE
    text = symptoms_text.lower()
    features = {
        col: int(any(kw in text for kw in keywords))
        for col, keywords in FEATURE_KEYWORDS.items()
    }
    fallback = _match_clinical_profile(symptoms_text)

    if any(features.values()):
        model = _get_ml_model()
        if model is not None:
            try:
                input_df = pd.DataFrame([features])
                pred = str(model.predict(input_df)[0])
                confidence = None
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(input_df)[0]
                    confidence = round(float(max(probs)) * 100, 1)
                profile = CONDITION_PROFILES.get(pred, fallback)
                matched_flags = [k for k, v in features.items() if v == 1]
                conf_note = f' (Model confidence: {confidence}%)' if confidence is not None else ''
                return {
                    'source': 'ml_model',
                    'label': SOURCE_METADATA['ml_model'],
                    'mode': _ML_MODEL_MODE,
                    'condition': f'{pred} — {profile["condition"]}',
                    'summary': (
                        f'{profile["summary"]} Matched ML features: {", ".join(matched_flags)}.{conf_note}'
                    ),
                    'remedies': profile['remedies'],
                    'precautions': profile['precautions'],
                    'links': _source_reference_links('ml_model', symptoms_text),
                }
            except Exception:
                # Retry once with an in-memory model if a pickled model fails predict()
                try:
                    rebuilt = _train_fallback_ml_model()
                    _ML_MODEL = rebuilt
                    _ML_MODEL_MODE = 'Local Model (Rebuilt)'
                    input_df = pd.DataFrame([features])
                    pred = str(rebuilt.predict(input_df)[0])
                    probs = rebuilt.predict_proba(input_df)[0]
                    confidence = round(float(max(probs)) * 100, 1)
                    profile = CONDITION_PROFILES.get(pred, fallback)
                    matched_flags = [k for k, v in features.items() if v == 1]
                    return {
                        'source': 'ml_model',
                        'label': SOURCE_METADATA['ml_model'],
                        'mode': 'Local Model (Rebuilt)',
                        'condition': f'{pred} — {profile["condition"]}',
                        'summary': (
                            f'{profile["summary"]} Matched ML features: {", ".join(matched_flags)}.'
                            f' (Model confidence: {confidence}%)'
                        ),
                        'remedies': profile['remedies'],
                        'precautions': profile['precautions'],
                        'links': _source_reference_links('ml_model', symptoms_text),
                    }
                except Exception:
                    pass

    return {
        'source': 'ml_model',
        'label': SOURCE_METADATA['ml_model'],
        'mode': 'Local Rule Fallback',
        'condition': fallback['condition'],
        'summary': (
            f'{fallback["summary"]} (Entered symptoms did not match the 5 binary ML flags: '
            'fever, cough, fatigue, high_bp, sugar.)'
        ),
        'remedies': fallback['remedies'],
        'precautions': fallback['precautions'],
        'links': _source_reference_links('ml_model', symptoms_text),
    }


def query_chatgpt(symptoms_text: str) -> dict:
    """Query OpenAI ChatGPT API for structured symptom insights, with offline fallback."""
    fallback = _match_clinical_profile(symptoms_text)
    api_key = os.getenv('OPENAI_API_KEY', '').strip()

    if api_key:
        try:
            resp = requests.post(
                'https://api.openai.com/v1/chat/completions',
                headers={
                    'Authorization': f'Bearer {api_key}',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': 'gpt-4o-mini',
                    'response_format': {'type': 'json_object'},
                    'messages': [
                        {
                            'role': 'system',
                            'content': (
                                'You are a careful medical triage assistant. Respond strictly in JSON '
                                'with keys: condition (string), summary (string), remedies (array of 3 strings), '
                                'precautions (array of 2 strings). Include a reminder to consult a clinician.'
                            ),
                        },
                        {
                            'role': 'user',
                            'content': f'Analyze these patient symptoms: {symptoms_text}',
                        },
                    ],
                    'temperature': 0.3,
                },
                timeout=10,
            )
            resp.raise_for_status()
            content = resp.json()['choices'][0]['message']['content']
            parsed = _parse_ai_json(content, fallback)
            return {
                'source': 'chatgpt',
                'label': SOURCE_METADATA['chatgpt'],
                'mode': 'Live OpenAI API',
                **parsed,
                'links': _source_reference_links('chatgpt', symptoms_text),
            }
        except Exception as exc:
            mode = f'Offline Fallback ({type(exc).__name__})'
    else:
        mode = 'Offline Fallback (Add OPENAI_API_KEY in .env for live API)'

    view = _get_fallback_view('chatgpt', symptoms_text)
    return {
        'source': 'chatgpt',
        'label': SOURCE_METADATA['chatgpt'],
        'mode': mode,
        'condition': view['condition'],
        'summary': view['summary'],
        'remedies': view['remedies'],
        'precautions': view['precautions'],
        'links': _source_reference_links('chatgpt', symptoms_text),
    }


def query_perplexity(symptoms_text: str) -> dict:
    """Query Perplexity Sonar API for citation-backed medical context, with fallback."""
    fallback = _match_clinical_profile(symptoms_text)
    api_key = os.getenv('PERPLEXITY_API_KEY', '').strip()
    links = _trusted_search_links(symptoms_text)[1:]

    if api_key:
        try:
            resp = requests.post(
                'https://api.perplexity.ai/chat/completions',
                headers={
                    'Authorization': f'Bearer {api_key}',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': 'sonar',
                    'messages': [
                        {
                            'role': 'system',
                            'content': (
                                'Provide concise, evidence-based clinical context for patient symptoms. '
                                'Return JSON with keys: condition (string), summary (string), '
                                'remedies (array of 3 strings), precautions (array of 2 strings).'
                            ),
                        },
                        {
                            'role': 'user',
                            'content': f'Symptoms: {symptoms_text}. What are likely causes, home care, and red flags?',
                        },
                    ],
                    'temperature': 0.2,
                },
                timeout=12,
            )
            resp.raise_for_status()
            payload = resp.json()
            content = payload['choices'][0]['message']['content']
            parsed = _parse_ai_json(content, fallback)
            citations = [
                {'title': f'Source {idx + 1}: {url}', 'url': url}
                for idx, url in enumerate(payload.get('citations', [])[:4])
            ]
            return {
                'source': 'perplexity',
                'label': SOURCE_METADATA['perplexity'],
                'mode': 'Live Perplexity API',
                **parsed,
                'links': citations or links,
            }
        except Exception as exc:
            mode = f'Offline Fallback ({type(exc).__name__})'
    else:
        mode = 'Offline Fallback (Add PERPLEXITY_API_KEY in .env for live API)'

    view = _get_fallback_view('perplexity', symptoms_text)
    return {
        'source': 'perplexity',
        'label': SOURCE_METADATA['perplexity'],
        'mode': mode,
        'condition': view['condition'],
        'summary': view['summary'],
        'remedies': view['remedies'],
        'precautions': view['precautions'],
        'links': links,
    }


def query_google_search(symptoms_text: str) -> dict:
    """Query Google Custom Search API for medical references, with direct search links fallback."""
    fallback = _match_clinical_profile(symptoms_text)
    api_key = os.getenv('GOOGLE_SEARCH_API_KEY', '').strip()
    cx = os.getenv('GOOGLE_SEARCH_CX', '').strip()
    links = _trusted_search_links(symptoms_text)

    if api_key and cx:
        try:
            resp = requests.get(
                'https://www.googleapis.com/customsearch/v1',
                params={
                    'key': api_key,
                    'cx': cx,
                    'q': f'{symptoms_text} symptoms causes treatment',
                    'num': 4,
                },
                timeout=8,
            )
            resp.raise_for_status()
            items = resp.json().get('items', [])
            if items:
                search_links = [
                    {
                        'title': item.get('title', 'Medical Reference'),
                        'url': item.get('link', '#'),
                        'snippet': item.get('snippet', ''),
                    }
                    for item in items
                ]
                snippets = ' | '.join(item.get('snippet', '') for item in items[:2] if item.get('snippet'))
                return {
                    'source': 'google_search',
                    'label': SOURCE_METADATA['google_search'],
                    'mode': 'Live Google Custom Search API',
                    'condition': fallback['condition'],
                    'summary': snippets or fallback['summary'],
                    'remedies': fallback['remedies'],
                    'precautions': fallback['precautions'],
                    'links': search_links,
                }
        except Exception as exc:
            mode = f'Direct Search Links ({type(exc).__name__})'
    else:
        mode = 'Curated Medical Search Links (Add GOOGLE_SEARCH_API_KEY & GOOGLE_SEARCH_CX in .env for live snippets)'

    view = _get_fallback_view('google_search', symptoms_text)
    return {
        'source': 'google_search',
        'label': SOURCE_METADATA['google_search'],
        'mode': mode,
        'condition': view['condition'],
        'summary': f'{view["summary"]} Query: "{symptoms_text}".',
        'remedies': view['remedies'],
        'precautions': view['precautions'],
        'links': links,
    }


def query_claude(symptoms_text: str) -> dict:
    """Query Anthropic Claude Messages API for symptom guidance, with offline fallback."""
    fallback = _match_clinical_profile(symptoms_text)
    api_key = os.getenv('ANTHROPIC_API_KEY', '').strip()

    if api_key:
        try:
            resp = requests.post(
                'https://api.anthropic.com/v1/messages',
                headers={
                    'x-api-key': api_key,
                    'anthropic-version': '2023-06-01',
                    'content-type': 'application/json',
                },
                json={
                    'model': 'claude-3-5-haiku-latest',
                    'max_tokens': 512,
                    'system': (
                        'You are a careful medical triage assistant. Respond strictly in JSON '
                        'with keys: condition (string), summary (string), remedies (array of 3 strings), '
                        'precautions (array of 2 strings).'
                    ),
                    'messages': [
                        {
                            'role': 'user',
                            'content': f'Patient symptoms: "{symptoms_text}". Provide structured assessment.',
                        }
                    ],
                },
                timeout=10,
            )
            resp.raise_for_status()
            text = resp.json()['content'][0]['text']
            parsed = _parse_ai_json(text, fallback)
            return {
                'source': 'claude',
                'label': SOURCE_METADATA['claude'],
                'mode': 'Live Claude API',
                **parsed,
                'links': _source_reference_links('claude', symptoms_text),
            }
        except Exception as exc:
            mode = f'Offline Fallback ({type(exc).__name__})'
    else:
        mode = 'Offline Fallback (Add ANTHROPIC_API_KEY in .env for live API)'

    view = _get_fallback_view('claude', symptoms_text)
    return {
        'source': 'claude',
        'label': SOURCE_METADATA['claude'],
        'mode': mode,
        'condition': view['condition'],
        'summary': view['summary'],
        'remedies': view['remedies'],
        'precautions': view['precautions'],
        'links': _source_reference_links('claude', symptoms_text),
    }


SOURCE_HANDLERS = {
    'ml_model': query_ml_model,
    'chatgpt': query_chatgpt,
    'perplexity': query_perplexity,
    'google_search': query_google_search,
    'claude': query_claude,
}


def analyze_symptoms(symptoms_text: str, source: str) -> dict:
    """Analyze symptoms for a single source or all sources ('all')."""
    if source == 'all':
        results = {key: handler(symptoms_text) for key, handler in SOURCE_HANDLERS.items()}
        return {'mode': 'all', 'results': results}

    handler = SOURCE_HANDLERS.get(source)
    if handler is None:
        raise ValueError(f'Unsupported prediction source: {source}')

    result = handler(symptoms_text)
    return {'mode': 'single', 'results': {source: result}}
