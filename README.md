# 📰 Latest News Classifier  

**An end-to-end Machine Learning project that classifies and visualizes the latest news in real time.**  

<p align="center">
  <img src="https://pydata.org/madrid2016/media/sponsor_files/Marca_KSchool_2_92dXGxf.png" height="82" width="300">
</p>  

---

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)  
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)  
![Flask](https://img.shields.io/badge/Flask-WebApp-lightgrey?logo=flask)  
![Heroku](https://img.shields.io/badge/Heroku-Deployed-7056bf?logo=heroku)  

---

## 📌 Table of Contents  
1. [Overview](#-overview)  
2. [Features](#-features)  
3. [Tech Stack](#-tech-stack)  
4. [Project Workflow](#-project-workflow)  
5. [Installation](#-installation)  
6. [Usage](#-usage)  
7. [Screenshots](#-screenshots)  
8. [Documentation](#-documentation)  
9. [Future Improvements](#-future-improvements)  
10. [Contact](#-contact)  

---

## 📌 Overview  

This project was developed as the **Final MSc in Data Science project at KSchool**.  

It demonstrates the **complete lifecycle of a Machine Learning project**, from **data collection** to **deployment**. The application scrapes news articles in real time, predicts their categories using a supervised ML model, and displays them on an interactive web dashboard.  

👉 **Live Demo**: [Latest News Classifier](https://latestnewsclassifier.herokuapp.com)  
> ⚠️ Note: The app performs live web scraping every time it runs. Some news sources may occasionally fail.  

---

## ✨ Features  
- 🔎 **Automated Web Scraping** – Collects live articles from multiple newspapers.  
- 🤖 **News Classification** – Predicts topics like politics, sports, economy, etc.  
- 📊 **Interactive Dashboard** – Browse and filter categorized news in real time.  
- 🛠️ **End-to-End Pipeline** – Data collection → Model training → Deployment.  

---

## 🛠️ Tech Stack  
- **Languages**: Python  
- **ML & Data**: `scikit-learn`, `pandas`, `numpy`  
- **Web Scraping**: `BeautifulSoup`, `Requests`  
- **Backend**: `Flask`  
- **Frontend**: HTML, CSS, JavaScript  
- **Deployment**: Heroku  

---

## 🔄 Project Workflow  

The project consists of the following main steps:  

1. **[Dataset Creation](./0.%20Latest%20News%20Classifier/01.%20Dataset%20Creation)**  
2. **[Exploratory Data Analysis](./0.%20Latest%20News%20Classifier/02.%20Exploratory%20Data%20Analysis)**  
3. **[Feature Engineering](./0.%20Latest%20News%20Classifier/03.%20Feature%20Engineering)**  
4. **[Model Training](./0.%20Latest%20News%20Classifier/04.%20Model%20Training)**  
5. **[News Scraping](./0.%20Latest%20News%20Classifier/05.%20News%20Scraping)**  
6. **[App Creation](./0.%20Latest%20News%20Classifier/06.%20App%20Creation)**  
7. **[Installation Guide](./0.%20Latest%20News%20Classifier/07.%20Annex%20-%20Installation)**  
8. **[Deployment Guide](./0.%20Latest%20News%20Classifier/08.%20Annex%20-%20Deployment)**  
9. **[Report (PDF)](./0.%20Latest%20News%20Classifier/09.%20Report/Latest%20News%20Classifier.pdf)**  
10. **[App Creation v2](./0.%20Latest%20News%20Classifier/10.%20App%20Creation%20v2)**  

---

## ⚙️ Installation  

### 1️⃣ Clone the Repository  
```bash
git clone https://github.com/miguelfzafra/Latest-News-Classifier.git
cd Latest-News-Classifier
```

### 2️⃣ Create Virtual Environment  
```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 3️⃣ Install Dependencies  
```bash
pip install -r requirements.txt
```

---

## ▶️ Usage  

Run the application locally:  

```bash
python app.py
```

Open your browser and visit:  
👉 [http://127.0.0.1:5000/](http://127.0.0.1:5000/)  

---

## 📸 Screenshots  


Example table:  

| Homepage | Classified News |
|----------|-----------------|
| ![Home](docs/images/home.png) | ![Classified News](docs/images/classified.png) |

---

## 📖 Documentation  

- 📂 **Full Notebooks** – [GitHub Repository](https://github.com/miguelfzafra/Latest-News-Classifier)  
- 📑 **Detailed Report** – [PDF](./0.%20Latest%20News%20Classifier/09.%20Report/Latest%20News%20Classifier.pdf)  

---

## 🚀 Future Improvements  
- Add multilingual support.  
- Integrate deep learning (BERT, transformers) for classification.  
- Improve scraping pipeline for reliability.  
- Enhance UI/UX with charts and visual analytics.  

---

## 📬 Contact  

For comments, suggestions, or collaborations:  

- 📧 Email: [miguel@mfz.es](mailto:miguel@mfz.es)  
- 💼 LinkedIn: [Miguel F. Zafra](https://www.linkedin.com/in/miguelfzafra/)  
- 🌍 Website: [mfz.es](http://mfz.es)  

---

⭐ If you found this project helpful, don’t forget to **star the repo**!
