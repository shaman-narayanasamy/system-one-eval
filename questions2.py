"""Question version 2: the expansion sets added 2026-09-30 (see plan/analysis-plan.md, Deviations).

questions.py (version 1) is frozen and untouched. Version 2 is frozen the same way before its first
model call: do not edit after results exist; add a version 3 and record the deviation instead.
Criteria paraphrase each dataset's own label definitions; sources are noted per question.
"""
import hashlib
import json

import questions as Q1

QUESTIONS = {
    # 21 CFR 7.3(m): recall classification definitions
    "openfda": {
        "type": "noul",
        "instructions": "Would the FDA classify the recall of the product in `product`, for the reason in `reason`, as Class I?",
        "criteria": {
            "true": "Class I: there is a reasonable probability that using or being exposed to the product will cause serious adverse health consequences or death",
            "false": "Class II or III: use may cause temporary or medically reversible harm, the probability of serious harm is remote, or harm is unlikely",
        },
    },
    # WCB annotation guide: stance of a central-bank sentence
    "wcb_stance": {
        "type": "noul",
        "instructions": "Does the central-bank sentence in `sentence` lean hawkish rather than dovish?",
        "criteria": {
            "true": "Hawkish: favours tighter monetary policy, such as higher rates or less stimulus, or stresses inflation risk",
            "false": "Dovish: favours looser monetary policy, such as lower rates or more stimulus, or stresses weak growth or employment",
        },
    },
    "wcb_forward": {
        "type": "noul",
        "instructions": "Is the central-bank sentence in `sentence` forward looking?",
        "criteria": {
            "true": "It is about the future: expectations, forecasts, projections, plans or intended policy",
            "false": "It describes past or current conditions or decisions",
        },
    },
    # LegalBench task descriptions (PrivacyQA, APP-350, OPP-115)
    "privacy_qa": {
        "type": "noul",
        "instructions": "Is the privacy-policy excerpt in `clause` relevant to the user's question in `question`?",
        "criteria": {
            "true": "The excerpt contains information that helps answer the question",
            "false": "The excerpt does not help answer the question",
        },
    },
    "privacy_entailment": {
        "type": "noul",
        "instructions": "Is the description in `description` a correct description of the privacy-policy excerpt in `clause`?",
        "criteria": {
            "true": "The excerpt states the practice the description names",
            "false": "The excerpt does not state the practice the description names",
        },
    },
    "opp_third_party": {
        "type": "noul",
        "instructions": "Does the privacy-policy excerpt in `clause` describe user information being shared with or collected by third parties?",
        "criteria": {
            "true": "It describes sharing user information with third parties, or third parties collecting it",
            "false": "It does not describe third-party sharing or collection",
        },
    },
    "opp_retention": {
        "type": "noul",
        "instructions": "Does the privacy-policy excerpt in `clause` describe how long user information is stored?",
        "criteria": {
            "true": "It states or limits how long user information is kept",
            "false": "It does not address how long user information is kept",
        },
    },
    # LegalBench insurance_policy_interpretation: A = covered, B = not covered, C = ambiguous
    "insurance": {
        "type": "noul",
        "instructions": "Is the claim in `claim` covered by the insurance policy in `policy`?",
        "criteria": {
            "true": "The policy covers the claim",
            "false": "The policy does not cover the claim",
        },
    },
    # PHEE: Adverse_event vs Potential_therapeutic_event
    "phee": {
        "type": "noul",
        "instructions": "Does the case-report sentence in `sentence` describe a harmful effect of a drug rather than a beneficial one?",
        "criteria": {
            "true": "It reports an adverse effect: harm, toxicity or a side effect attributed to the drug",
            "false": "It reports a potential therapeutic effect: the drug helped the patient's condition",
        },
    },
}

VERSION = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True).encode()).hexdigest()[:12]


def lookup(name):
    """(question, questions version) for any set, version 1 or 2."""
    if name in Q1.QUESTIONS:
        return Q1.QUESTIONS[name], Q1.VERSION
    return QUESTIONS[name], VERSION
