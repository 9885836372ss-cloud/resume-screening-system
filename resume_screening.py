import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read resumes
df = pd.read_csv("resumes.csv")

# Read job description
with open("job_description.txt", "r") as file:
    job_description = file.read()

# Combine job description and resumes
documents = [job_description] + df["Resume"].tolist()

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

# Similarity Scores
similarity_scores = cosine_similarity(
    tfidf_matrix[0:1],
    tfidf_matrix[1:]
)

# Convert to percentage
df["Match Score"] = (similarity_scores.flatten() * 100).round(2)

# Required Skills
required_skills = [
    "python",
    "machine learning",
    "sql",
    "pandas",
    "numpy",
    "scikit-learn",
    "git"
]

# Skill Gap Analysis
missing_skills = []

for resume in df["Resume"]:

    resume = resume.lower()

    missing = []

    for skill in required_skills:

        if skill not in resume:
            missing.append(skill)

    missing_skills.append(", ".join(missing))

df["Missing Skills"] = missing_skills

# Ranking
df = df.sort_values(
    by="Match Score",
    ascending=False
)

# Save Results
df.to_csv(
    "ranked_candidates.csv",
    index=False
)

print("\n===== Candidate Rankings =====\n")

for i, row in enumerate(df.itertuples(), start=1):

    print(
        f"{i}. {row.Candidate} - "
        f"{row._3}%"
    )

print("\nResults saved to ranked_candidates.csv")

# Visualization
plt.figure(figsize=(10,5))

plt.bar(
    df["Candidate"],
    df["Match Score"]
)

plt.title("Resume Match Scores")
plt.xlabel("Candidates")
plt.ylabel("Match Score (%)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()