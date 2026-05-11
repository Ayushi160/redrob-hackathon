import math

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

    # DevOps / Cloud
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
    "figma": "figma",
}

resumes = [

    {
        "name": "Arjun Sharma",
        "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"
    },

    {
        "name": "Priya Nair",
        "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"
    },

    {
        "name": "Rahul Gupta",
        "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"
    },

    {
        "name": "Sneha Patel",
        "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"
    },

    {
        "name": "Vikram Singh",
        "skills": "C++, Algoritms, Data Structure, competitive programming, python"
    },

    {
        "name": "Ananya Krishnan",
        "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"
    },

    {
        "name": "Karan Mehta",
        "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"
    },

    {
        "name": "Deepika Rao",
        "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"
    },

    {
        "name": "Aditya Kumar",
        "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"
    },

    {
        "name": "Meera Iyer",
        "skills": "python, R, statistics, ML, regression, clustering, Power-BI"
    }

]

jds = [

    {
        "id": "JD-1",
        "company": "Kakao",
        "role": "ML Engineer",
        "skills": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"
    },

    {
        "id": "JD-2",
        "company": "Naver",
        "role": "Backend Engineer",
        "skills": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"
    },

    {
        "id": "JD-3",
        "company": "Line",
        "role": "Frontend Engineer",
        "skills": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"
    }

]


def apply_skill_aliases(skill_string):

    skills = skill_string.lower().replace(",", " ").split()

    normalized_skills = []

    i = 0

    while i < len(skills):

        if i < len(skills) - 1 and f"{skills[i]} {skills[i+1]}" in SKILL_ALIASES:

            normalized_skills.append(
                SKILL_ALIASES[f"{skills[i]} {skills[i+1]}"]
            )

            i += 2

        elif skills[i] in SKILL_ALIASES:

            normalized_skills.append(
                SKILL_ALIASES[skills[i]]
            )

            i += 1

        else:

            i += 1

    return sorted(list(set(normalized_skills)))


# NORMALIZE RESUMES

for r in resumes:

    r["norm"] = apply_skill_aliases(r["skills"])


# BUILD VOCABULARY

vocab = sorted(set(

    skill

    for r in resumes

    for skill in r["norm"]

))


# DOCUMENT FREQUENCY

df = {}

for skill in vocab:

    count = 0

    for r in resumes:

        if skill in r["norm"]:

            count += 1

    df[skill] = count


# IDF VALUES

idf = {}

for skill in vocab:

    idf[skill] = math.log(10 / df[skill])


# RESUME TF-IDF VECTORS

resume_vectors = {}

for r in resumes:

    vec = []

    n = len(r["norm"])

    for skill in vocab:

        if skill in r["norm"]:

            tf = 1 / n

            vec.append(tf * idf[skill])

        else:

            vec.append(0)

    resume_vectors[r["name"]] = vec


# JD BINARY VECTORS

jd_vectors = {}

for jd in jds:

    norm = apply_skill_aliases(jd["skills"])

    vec = []

    for skill in vocab:

        if skill in norm:

            vec.append(1)

        else:

            vec.append(0)

    jd_vectors[jd["id"]] = vec


# COSINE SIMILARITY

def cosine(a, b):

    dot = sum(x * y for x, y in zip(a, b))

    mag_a = math.sqrt(sum(x * x for x in a))

    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0 or mag_b == 0:

        return 0

    return dot / (mag_a * mag_b)


# FINAL RESULTS

print("\nFINAL RESULTS:\n")

for jd in jds:

    scores = []

    for r in resumes:

        sim = cosine(

            resume_vectors[r["name"]],

            jd_vectors[jd["id"]]

        )

        scores.append(

            (r["name"], round(sim, 2))

        )

    scores.sort(

        key=lambda x: (-x[1], x[0])

    )

    top3 = scores[:3]

    formatted = ", ".join(

        [f"{name}({score:.2f})" for name, score in top3]

    )

    print(f"{jd['id']} — {jd['company']} ({jd['role']})")

    print(formatted)

    print()