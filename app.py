from flask import Flask, render_template, request, jsonify
from ibm_watson_machine_learning.foundation_models import Model
import os

app = Flask(__name__)

# Load environment variables for the API keys and other configurations
watsonx_API = os.getenv("WATSONX_API")
project_id = os.getenv("PROJECT_ID")
space_id = None
verify = False

model_id = "meta-llama/llama-2-13b-chat"

my_credentials = {
    'apikey': watsonx_API,
    "url": "https://eu-de.ml.cloud.ibm.com"
}

gen_parms = {
    "max_new_tokens": 1024,
    "temperature": 0.7
}

model = Model(model_id, my_credentials, gen_parms, project_id, space_id, verify)

# Index route (Homepage)
@app.route('/')
def index():
    return render_template('index.html')

# Resume Polisher route
@app.route('/polish_resume', methods=['GET', 'POST'])
def polish_resume():
    if request.method == 'POST':
        position_name = request.form['position_name']
        resume_content = request.form['resume_content']
        polish_prompt = request.form.get('polish_prompt', "")

        if not position_name or not resume_content:
            return jsonify({"error": "Position name and resume content are required"}), 400

        prompt_use = f"Suggest improvements for the following resume content: '{resume_content}' to better align with the requirements and expectations of a {position_name} position. Return the polished version, highlighting necessary adjustments for clarity, relevance, and impact in relation to the targeted role."

        if polish_prompt.strip():
            prompt_use = f"Given the resume content: '{resume_content}', polish it based on the following instructions: {polish_prompt} for the {position_name} position."

        generated_response = model.generate(prompt_use)
        polished_content = generated_response["results"][0]["generated_text"]
        return jsonify({
            'polished_content': polished_content
        })
        
    return render_template('polish_resume.html')

# Cover Letter Generator route
@app.route('/generate_cover_letter', methods=['GET', 'POST'])
def generate_cover_letter():
    if request.method == 'POST':
        company_name = request.form['company_name']
        position_name = request.form['position_name']
        job_description = request.form['job_description']
        resume_content = request.form['resume_content']

        if not company_name or not position_name or not job_description or not resume_content:
            return jsonify({"error": "Company name, position name, job description, and resume content are required"}), 400

        prompt = f"Generate a customized cover letter using the company name: {company_name}, the position applied for: {position_name}, and the job description: {job_description}. Ensure the cover letter highlights my qualifications and experience as detailed in the resume content: {resume_content}. Adapt the content carefully to avoid including experiences not present in my resume but mentioned in the job description."

        generated_response = model.generate(prompt)
        cover_letter = generated_response["results"][0]["generated_text"]
        return jsonify({
            'cover_letter': cover_letter
        })
        
    return render_template('cover_letter.html')

# Career Advisor route
@app.route('/generate_career_advice', methods=['GET', 'POST'])
def generate_career_advice():
    if request.method == 'POST':
        position_applied = request.form['position_applied']
        job_description = request.form['job_description']
        resume_content = request.form['resume_content']

        if not position_applied or not job_description or not resume_content:
            return jsonify({"error": "Position applied, job description, and resume content are required"}), 400

        prompt = f"Considering the job description: {job_description}, and the resume provided: {resume_content}, identify areas for enhancement in the resume. Offer specific suggestions on how to improve these aspects to better match the job requirements and increase the likelihood of being selected for the position of {position_applied}."
        
        generated_response = model.generate(prompt)
        career_advice = generated_response["results"][0]["generated_text"]
        return jsonify({
            'career_advice': career_advice
        })
        
    return render_template('career_advice.html')

if __name__ == "__main__":
    app.run(port=7860, host='0.0.0.0', debug=False)
