@echo off
python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run streamlit_app.py
pause
