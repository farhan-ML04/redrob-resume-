import math
import re
from collections import defaultdict

resumes = {

    "Arjun Sharma":
    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",

    "Priya Nair":
    "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",

    "Rahul Gupta":
    "Java, Spring Boot, MySql, Microservices, Docker, kubernates",

    "Sneha Patel":
    "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",

    "Vikram Singh":
    "C++, Algoritms, Data Structure, competitive programming, python",

    "Ananya Krishnan":
    "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",

    "Karan Mehta":
    "Python, Sklearn, XGboost, feature engineering, SQL, tableau",

    "Deepika Rao":
    "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",

    "Aditya Kumar":
    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",

    "Meera Iyer":
    "python, R, statistics, ML, regression, clustering, Power-BI"
}

jds = {

    "JD-1":
    """
    Python, Machine Learning, Deep Learning,
    TensorFlow, PyTorch, SQL, Data Visualization,
    NLP, BERT, Feature Engineering, Statistics
    """,

    "JD-2":
    """
    Java, Spring Boot, MySQL, PostgreSQL,
    Microservices, Docker, Kubernetes,
    REST API, CI/CD, Redis
    """,

    "JD-3":
    """
    JavaScript, React, Vue, TypeScript,
    REST API, HTML/CSS,
    Node.js, GraphQL, Redux, Jest, AWS
    """
}

SKILL_ALIASES = {

    # Languages
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",

    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",

    # Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",

    # Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",

    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",

    # DevOps
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",

    # Mobile
    "android": "android",
    "firebase": "firebase",

    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",

    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma"
}

def normalize_skills(skill_text):

    tokens = [x.strip().lower() for x in skill_text.split(",")]

    normalized = []

    for token in tokens:

        token = re.sub(r"\s+", " ", token.strip())

        if token in SKILL_ALIASES:
            normalized.append(SKILL_ALIASES[token])

    # Remove duplicates
    normalized = list(set(normalized))

    return normalized


normalized_resumes = {}

for name, skills in resumes.items():

    normalized_resumes[name] = normalize_skills(skills)

print(normalized_resumes)


vocab_set = set()

for skills in normalized_resumes.values():

    vocab_set.update(skills)

vocabulary = sorted(vocab_set)

print(vocabulary)

df = defaultdict(int)

for skill in vocabulary:

    for skills in normalized_resumes.values():

        if skill in skills:

            df[skill] += 1

print(df)

idf = {}

for skill in vocabulary:

    idf[skill] = math.log(10 / df[skill])

print(idf)

resume_vectors = {}

for name, skills in normalized_resumes.items():

    total_skills = len(skills)

    vector = []

    for vocab_skill in vocabulary:

        if vocab_skill in skills:

            tf = 1 / total_skills

            tfidf = tf * idf[vocab_skill]

        else:

            tfidf = 0

        vector.append(tfidf)

    resume_vectors[name] = vector

    jd_vectors = {}

for jd_name, jd_text in jds.items():

    jd_skills = normalize_skills(jd_text)

    vector = []

    for vocab_skill in vocabulary:

        if vocab_skill in jd_skills:

            vector.append(1)

        else:

            vector.append(0)

    jd_vectors[jd_name] = vector


def cosine_similarity(a, b):

    dot_product = 0

    for x, y in zip(a, b):

        dot_product += x * y

    norm_a = math.sqrt(sum(x * x for x in a))

    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:

        return 0

    return dot_product / (norm_a * norm_b)


score = cosine_similarity(
    resume_vectors["Arjun Sharma"],
    jd_vectors["JD-1"]
)

print(score)

results = {}

for jd_name, jd_vector in jd_vectors.items():

    scores = []

    for candidate, resume_vector in resume_vectors.items():

        score = cosine_similarity(
            resume_vector,
            jd_vector
        )

        scores.append((candidate, score))

    # Sort:
    # Higher score first
    # Alphabetical for ties

    scores.sort(
        key=lambda x: (-x[1], x[0])
    )

    results[jd_name] = scores[:3]

companies = {
    "JD-1": "Kakao (ML Engineer)",
    "JD-2": "Naver (Backend Engineer)",
    "JD-3": "Line (Frontend Engineer)"
}

for jd in ["JD-1", "JD-2", "JD-3"]:

    print(f"\n{jd} — {companies[jd]}")

    output = []

    for candidate, score in results[jd]:

        output.append(
            f"{candidate}({score:.2f})"
        )

    print(", ".join(output))