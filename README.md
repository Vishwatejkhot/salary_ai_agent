# 🤖 AI Salary Intelligence Platform

An end-to-end **Machine Learning + Generative AI application** that predicts AI/ML salaries and provides career guidance using an AI assistant.

This project combines:

* **Salary Prediction Model (XGBoost)**
* **Interactive Dashboard (Streamlit)**
* **Retrieval Augmented Generation (RAG)**
* **AI Career Assistant using LangChain + Groq**
* **Feature Importance & Model Insights**

---

# 🚀 Features

### 💰 Salary Prediction

Predict expected salary based on:

* Years of experience
* Python skills
* SQL skills
* Machine Learning knowledge
* Deep Learning knowledge
* Cloud skills

Powered by an **XGBoost regression model** trained on job data.

---

### 📊 Model Insights

Explore the model’s behavior using:

* Feature importance visualization
* Key factors affecting salary predictions

---

### 🤖 AI Career Assistant

Chat with an AI assistant to get:

* Career advice for AI/ML roles
* Skills required for high-paying jobs
* Salary factors in AI careers
* General AI career guidance

The chatbot uses:

* **LangChain**
* **Groq LLM**
* **RAG knowledge retrieval**

---

# 🏗️ Project Architecture

```
salary_ai_agent
│
├── data
│   └── jobs.csv
│
├── models
│   ├── salary_xgb_model.pkl
│   └── model_features.pkl
│
├── rag
│   ├── knowledge.txt
│   └── vector_db
│
├── src
│   ├── train_model.py
│   ├── predict.py
│   ├── rag_pipeline.py
│   └── agent.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository:

```
git clone https://github.com/yourusername/salary-ai-platform.git
cd salary-ai-platform
```

Create virtual environment (recommended):

```
python -m venv .venv
```

Activate environment:

**Windows**

```
.venv\Scripts\activate
```

**Mac / Linux**

```
source .venv/bin/activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file in the root directory.

```
GROQ_API_KEY=your_groq_api_key
```

You can get an API key from:

https://console.groq.com

---

# 🧠 Train the Model

Run the training script:

```
python src/train_model.py
```

This will generate:

```
models/salary_xgb_model.pkl
models/model_features.pkl
```

---

# 🧾 Create Vector Database (RAG)

Run:

```
python src/create_vector_db.py
```

This creates the FAISS vector store used by the chatbot.

---

# ▶️ Run the Application

Start the Streamlit dashboard:

```
streamlit run app.py
```

Then open:

```
http://localhost:8501
```

---

# 📊 Example Dashboard

The application contains:

### Salary Predictor

Predict salaries using ML features.

### Model Insights

Understand which features affect salary predictions.

### AI Career Assistant

Chat with an AI system to get career advice.

---

# 🧠 Tech Stack

Machine Learning

* Python
* Scikit-learn
* XGBoost

AI / LLM

* LangChain
* Groq API
* FAISS Vector Database

Frontend

* Streamlit

Data Processing

* Pandas
* NumPy

Visualization

* Matplotlib

---

# 📈 Future Improvements

Possible enhancements:

* Agentic AI that calls the prediction model directly from chat
* Resume skill analysis
* Salary trend visualization
* Job market analytics dashboard
* Deployment on cloud (AWS / GCP)

---

# 👨‍💻 Author

**Vishwatej Khot**

AI/ML Engineer

---

# ⭐ Support

If you found this project helpful:

⭐ Star the repository
🍴 Fork the project
💡 Contribute improvements
