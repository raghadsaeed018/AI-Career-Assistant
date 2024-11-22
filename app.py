from flask import Flask, request, jsonify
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

# Resume Polisher route
@app.route('/polish_resume', methods=['POST'])
def polish_resume():
    data = request.get_json()
    position_name = data.get('position_name')
    resume_content = data.get('resume_content')
    polish_prompt = data.get('polish_prompt', "")

    if not position_name or not resume_content:
        return jsonify({"error": "Position name and resume content are required"}), 400
    
    prompt_use = f"Suggest improvements for the following resume content: '{resume_content}' to better align with the requirements and expectations of a {position_name} position. Return the polished version, highlighting necessary adjustments for clarity, relevance, and impact in relation to the targeted role."
    
    if polish_prompt.strip():
        prompt_use = f"Given the resume content: '{resume_content}', polish it based on the following instructions: {polish_prompt} for the {position_name} position."

    generated_response = model.generate(prompt_use)
    polished_content = generated_response["results"][0]["generated_text"]
    
    return jsonify({"polished_resume": polished_content})

# Cover Letter Generator route
@app.route('/generate_cover_letter', methods=['POST'])
def generate_cover_letter():
    data = request.get_json()
    company_name = data.get('company_name')
    position_name = data.get('position_name')
    job_description = data.get('job_description')
    resume_content = data.get('resume_content')

    if not company_name or not position_name or not job_description or not resume_content:
        return jsonify({"error": "Company name, position name, job description, and resume content are required"}), 400
    
    prompt = f"Generate a customized cover letter using the company name: {company_name}, the position applied for: {position_name}, and the job description: {job_description}. Ensure the cover letter highlights my qualifications and experience as detailed in the resume content: {resume_content}. Adapt the content carefully to avoid including experiences not present in my resume but mentioned in the job description."

    generated_response = model.generate(prompt)
    cover_letter = generated_response["results"][0]["generated_text"]
    
    return jsonify({"cover_letter": cover_letter})

# Career Advisor route
@app.route('/generate_career_advice', methods=['POST'])
def generate_career_advice():
    data = request.get_json()
    position_applied = data.get('position_applied')
    job_description = data.get('job_description')
    resume_content = data.get('resume_content')

    if not position_applied or not job_description or not resume_content:
        return jsonify({"error": "Position applied, job description, and resume content are required"}), 400

    prompt = f"Considering the job description: {job_description}, and the resume provided: {resume_content}, identify areas for enhancement in the resume. Offer specific suggestions on how to improve these aspects to better match the job requirements and increase the likelihood of being selected for the position of {position_applied}."
    
    generated_response = model.generate(prompt)
    career_advice = generated_response["results"][0]["generated_text"]
    
    return jsonify({"career_advice": career_advice})

if __name__ == '__main__':
    app.run(debug=True)
