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


def _match_clinical_profile(symptoms_text: str) -> dict:
    """Match free-text symptoms to the closest structured clinical guidance profile."""
    text = symptoms_text.lower()
    if any(k in text for k in FEATURE_KEYWORDS['high_bp']):
        return CONDITION_PROFILES['Hypertension']
    if any(k in text for k in FEATURE_KEYWORDS['sugar']):
        return CONDITION_PROFILES['Diabetes']
    if any(k in text for k in FEATURE_KEYWORDS['fever']) and any(
        k in text for k in FEATURE_KEYWORDS['cough']
    ):
        return CONDITION_PROFILES['Flu']
    if any(k in text for k in FEATURE_KEYWORDS['fever']):
        return CONDITION_PROFILES['Malaria']
    if any(k in text for k in FEATURE_KEYWORDS['cough']):
        return CONDITION_PROFILES['Flu']
    if 'headache' in text or 'migraine' in text:
        return CONDITION_PROFILES['headache']
    if 'stomach' in text or 'abdom' in text or 'nausea' in text or 'gastric' in text:
        return CONDITION_PROFILES['stomach']
    if 'skin' in text or 'allergy' in text or 'rash' in text or 'itch' in text:
        return CONDITION_PROFILES['skin']
    return CONDITION_PROFILES['default']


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
                    'links': [],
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
                        'links': [],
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
        'links': [],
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
                'links': [],
            }
        except Exception as exc:
            mode = f'Offline Fallback ({type(exc).__name__})'
    else:
        mode = 'Offline Fallback (Add OPENAI_API_KEY in .env for live API)'

    return {
        'source': 'chatgpt',
        'label': SOURCE_METADATA['chatgpt'],
        'mode': mode,
        'condition': fallback['condition'],
        'summary': f'AI Triage Perspective: {fallback["summary"]}',
        'remedies': fallback['remedies'],
        'precautions': fallback['precautions'],
        'links': [],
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

    return {
        'source': 'perplexity',
        'label': SOURCE_METADATA['perplexity'],
        'mode': mode,
        'condition': fallback['condition'],
        'summary': f'Evidence & Reference Synthesis: {fallback["summary"]}',
        'remedies': fallback['remedies'],
        'precautions': fallback['precautions'],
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

    return {
        'source': 'google_search',
        'label': SOURCE_METADATA['google_search'],
        'mode': mode,
        'condition': f'Search Insights: {fallback["condition"]}',
        'summary': (
            f'Top clinical references for "{symptoms_text}". '
            f'Baseline summary: {fallback["summary"]}'
        ),
        'remedies': fallback['remedies'],
        'precautions': fallback['precautions'],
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
                'links': [],
            }
        except Exception as exc:
            mode = f'Offline Fallback ({type(exc).__name__})'
    else:
        mode = 'Offline Fallback (Add ANTHROPIC_API_KEY in .env for live API)'

    return {
        'source': 'claude',
        'label': SOURCE_METADATA['claude'],
        'mode': mode,
        'condition': fallback['condition'],
        'summary': f'Claude Clinical Guidance: {fallback["summary"]}',
        'remedies': fallback['remedies'],
        'precautions': fallback['precautions'],
        'links': [],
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
