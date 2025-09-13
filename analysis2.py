import re
import pandas as pd
import spacy
from tqdm import tqdm   # progress bar

# ========== Load Data ==========
input_path = r"C:\Users\irisL\Downloads\JA\Job Search.xlsx"
output_path = r"C:\Users\irisL\Downloads\job_search_structured.xlsx"

df = pd.read_excel(input_path)

# ========== Load NLP Model ==========
nlp = spacy.load("en_core_web_sm")

# ========== Dictionaries ==========
essential_skills = [
    "python", "sql", "db2", "mysql", "postgresql", "aurora sql", "power bi",
    "databricks", "snowflake", "ssrs", "ssis", "kafka", "sns", "sqs",
    "informatica", "aws", "s3", "gcp", "bigquery", "dbt", "cloud functions",
    "etl", "data warehouse", "tableau"
]

additional_skills = [
    "restassured", "microservices", "azure", "bi reports", "data visualization",
    "cloud migration", "tosca", "automation", "salesforce", "hadoop",
    "ci/cd", "gitlab", "jenkins", "docker", "kubernetes"
]

soft_skills = [
    "communication", "teamwork", "collaboration", "problem solving", 
    "analytical", "leadership", "attention to detail", "adaptability", 
    "self starter", "values driven", "innovation", "stakeholder engagement",
    "time management", "critical thinking", "flexibility"
]

industry_map = {
    "Finance": ["banking", "financial", "insurance", "capital markets"],
    "Non-Profit": ["non-profit", "ngo", "charity", "fundraising"],
    "Technology": ["software", "it", "technology", "cloud"],
    "Healthcare": ["health", "hospital", "medical"],
    "Education": ["university", "education", "training"],
    "Government": ["government", "public sector", "council"]
}

# ========== Extraction Functions ==========

def pad_list(lst, length=8):
    """Pad list with None until it reaches the desired length."""
    return lst + [None] * (length - len(lst))

def extract_role_title(text, title_col):
    titles = [title_col] if title_col else []
    match = re.findall(r"\b(etl tester|etl test engineer|data engineer|analyst|developer|consultant|tester)\b", text.lower())
    titles.extend(match)
    return ", ".join(set([t.title() for t in titles if t]))

def extract_responsibilities(text, max_resps=8):
    doc = nlp(text)
    resp = []
    for sent in doc.sents:
        if any(v.lemma_ in ["design", "build", "develop", "test", "validate", "maintain", "enable", "support", "lead", "manage"]
               for v in sent if v.pos_ == "VERB"):
            resp.append(sent.text.strip())
    return resp[:max_resps]

def extract_skills(text, dictionary, max_skills=8):
    found = [skill for skill in dictionary if skill.lower() in text.lower()]
    return found[:max_skills] if found else []

def extract_requirements(text):
    reqs = []
    years = re.findall(r"(\d+)\+?\s+years?", text.lower())
    if years:
        reqs.append(f"Experience: {', '.join(years)} years")
    if re.search(r"visa|working rights", text, re.IGNORECASE):
        reqs.append("Visa / Working Rights required")
    if re.search(r"cover letter|resume|cv", text, re.IGNORECASE):
        reqs.append("Cover Letter & Resume required")
    if re.search(r"bachelor|master|phd|degree", text, re.IGNORECASE):
        reqs.append("Educational qualification mentioned")
    return "; ".join(reqs) if reqs else None

def extract_work_type(text):
    for wt in ["hybrid", "remote", "on-site", "flexible"]:
        if wt in text.lower():
            return wt.capitalize()
    return None

def extract_industry(text, sector_val):
    text_lower = (text or "").lower() + " " + (sector_val or "").lower()
    for industry, keywords in industry_map.items():
        if any(k in text_lower for k in keywords):
            return industry
    return "Other"

# ========== Apply Extraction with Progress ==========
tqdm.pandas(desc="Processing Job Descriptions")

# Role Title
df["Role Title"] = df.progress_apply(lambda row: extract_role_title(str(row["description"]), str(row.get("title", ""))), axis=1)

# Responsibilities
resp_list = df["description"].fillna("").progress_apply(lambda t: extract_responsibilities(t, max_resps=8))
resp_df = pd.DataFrame(resp_list.tolist(), columns=[f"Resp_{i+1}" for i in range(8)])

# Skills
df["Essential Skills List"] = df["description"].fillna("").progress_apply(lambda t: pad_list(extract_skills(t, essential_skills), 8))
df["Additional Skills List"] = df["description"].fillna("").progress_apply(lambda t: pad_list(extract_skills(t, additional_skills), 8))
df["Soft Skills List"] = df["description"].fillna("").progress_apply(lambda t: pad_list(extract_skills(t, soft_skills), 8))

# Expand into fixed 8 columns each
ess_df = pd.DataFrame(df["Essential Skills List"].tolist(), columns=[f"Essential_{i+1}" for i in range(8)])
add_df = pd.DataFrame(df["Additional Skills List"].tolist(), columns=[f"Additional_{i+1}" for i in range(8)])
soft_df = pd.DataFrame(df["Soft Skills List"].tolist(), columns=[f"Soft_{i+1}" for i in range(8)])

# Requirements / Work Type / Industry
df["Requirements"] = df["description"].fillna("").progress_apply(extract_requirements)
df["Work Type"] = df["description"].fillna("").progress_apply(extract_work_type)
df["Industry"] = df.progress_apply(lambda row: extract_industry(str(row["description"]), str(row.get("sector", ""))), axis=1)

# ========== Build Final Structured Dataset ==========
df_out = pd.concat([
    df[["Role Title", "Requirements", "Work Type", "Industry"]],
    resp_df,
    ess_df,
    add_df,
    soft_df
], axis=1)

# ========== Save to Excel ==========
df_out.to_excel(output_path, index=False)
print(f"Structured job data exported to {output_path}")
