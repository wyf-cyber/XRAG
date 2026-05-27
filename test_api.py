#!/usr/bin/env python3
"""
Streamlit app for testing RAG Document Chatbot API
"""
import streamlit as st
import requests
import json
import time
import os
import mimetypes
import base64
from PIL import Image
from io import BytesIO
import tempfile

BASE_URL = "http://localhost:9881"

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot API Tester",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

def clear_database():
    """Clear the vector database"""
    with st.spinner("Clearing database..."):
        url = f"{BASE_URL}/clear-database"
        response = requests.post(url)
        st.success("Database cleared successfully!")
        st.json(response.json())
    return response.json()

def upload_document(uploaded_file):
    """Upload a document from Streamlit file uploader"""
    if not uploaded_file:
        st.warning("Please upload a file first.")
        return None
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        # Write the uploaded file to the temporary file
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        with st.spinner("Uploading document..."):
            url = f"{BASE_URL}/upload-document"
            
            # Get file info
            file_name = os.path.basename(uploaded_file.name)
            file_ext = os.path.splitext(file_name)[1].lower()
            content_type = mimetypes.guess_type(file_name)[0]
            
            # If content type is unknown, set a default based on extension
            if not content_type:
                content_type_map = {
                    '.pdf': 'application/pdf',
                    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                    '.doc': 'application/msword',
                    '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    '.xls': 'application/vnd.ms-excel',
                    '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
                    '.ppt': 'application/vnd.ms-powerpoint',
                    '.txt': 'text/plain',
                    '.md': 'text/markdown',
                    '.html': 'text/html',
                    '.rtf': 'application/rtf',
                    '.odt': 'application/vnd.oasis.opendocument.text'
                }
                content_type = content_type_map.get(file_ext, 'application/octet-stream')
            
            # Send the file
            with open(tmp_path, 'rb') as file:
                files = {'file': (file_name, file, content_type)}
                response = requests.post(url, files=files)
            
            response_json = response.json()
            st.success(f"Document {file_name} uploaded!")
            st.json(response_json)
            
            # Get the job_id from the response to track progress
            job_id = response_json.get('job_id')
            
            if job_id:
                st.info(f"Tracking job status for job_id: {job_id}")
                
                # Create a placeholder for status updates
                status_placeholder = st.empty()
                
                # Poll job status until it's completed or failed
                return monitor_job_status(job_id, status_placeholder)
            
            return response_json
    finally:
        # Clean up the temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def upload_image(uploaded_file):
    """Upload an image file from Streamlit file uploader"""
    if not uploaded_file:
        st.warning("Please upload an image file first.")
        return None
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        # Write the uploaded file to the temporary file
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        with st.spinner("Uploading image..."):
            url = f"{BASE_URL}/upload-image"
            
            # Get file info
            file_name = os.path.basename(uploaded_file.name)
            file_ext = os.path.splitext(file_name)[1].lower()
            content_type = mimetypes.guess_type(file_name)[0]
            
            # If content type is unknown, set a default based on extension
            if not content_type:
                content_type_map = {
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg',
                    '.png': 'image/png',
                    '.gif': 'image/gif',
                    '.bmp': 'image/bmp',
                    '.webp': 'image/webp'
                }
                content_type = content_type_map.get(file_ext, 'application/octet-stream')
            
            # Send the file
            with open(tmp_path, 'rb') as file:
                files = {'file': (file_name, file, content_type)}
                response = requests.post(url, files=files)
            
            response_json = response.json()
            st.success(f"Image {file_name} uploaded!")
            st.json(response_json)
            
            # Get the job_id from the response to track progress
            job_id = response_json.get('job_id')
            
            if job_id:
                st.info(f"Tracking job status for job_id: {job_id}")
                
                # Create a placeholder for status updates
                status_placeholder = st.empty()
                
                # Poll job status until it's completed or failed
                return monitor_job_status(job_id, status_placeholder)
            
            return response_json
    finally:
        # Clean up the temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def process_image_url(image_url):
    """Process an image from a URL or local file path"""
    if not image_url:
        st.warning("Please enter an image URL first.")
        return None
    
    with st.spinner("Processing image from URL..."):
        url = f"{BASE_URL}/process-image-url"
        
        payload = {"image_url": image_url}
        response = requests.post(url, json=payload)
        
        response_json = response.json()
        st.success("Image URL processing initiated!")
        st.json(response_json)
        
        # Get the job_id from the response to track progress
        job_id = response_json.get('job_id')
        
        if job_id:
            st.info(f"Tracking job status for job_id: {job_id}")
            
            # Create a placeholder for status updates
            status_placeholder = st.empty()
            
            # Poll job status until it's completed or failed
            return monitor_job_status(job_id, status_placeholder)
        
        return response_json

def monitor_job_status(job_id, status_placeholder, polling_interval=2, max_attempts=30):
    """Poll the job status endpoint until the job completes or fails"""
    url = f"{BASE_URL}/job-status/{job_id}"
    attempts = 0
    
    final_status = None
    
    while attempts < max_attempts:
        try:
            response = requests.get(url)
            if response.status_code != 200:
                status_placeholder.error(f"Error checking job status: {response.status_code} - {response.text}")
                break
                
            status_data = response.json()
            status = status_data.get('status')
            message = status_data.get('message')
            
            # Update the status placeholder
            if status == "completed":
                status_placeholder.success(f"Job completed: {message}")
            elif status == "failed":
                status_placeholder.error(f"Job failed: {message}")
            else:
                status_placeholder.info(f"Job status: {status} - {message}")
            
            # If job is no longer processing, break the loop
            if status in ['completed', 'failed']:
                final_status = status_data
                break
                
            # Wait before next poll
            time.sleep(polling_interval)
            attempts += 1
            
        except Exception as e:
            status_placeholder.error(f"Error polling job status: {e}")
            break
    
    if attempts >= max_attempts:
        status_placeholder.warning("Max polling attempts reached, job may still be processing")
    
    return final_status

def chat(query):
    """Send a chat message to the API"""
    if not query:
        st.warning("Please enter a query first.")
        return None
    
    with st.spinner("Getting response..."):
        url = f"{BASE_URL}/chat"
        payload = {"query": query}
        response = requests.post(url, json=payload)
        
        response_data = response.json()
        answer = response_data.get('answer', "")
        images = response_data.get('images', [])
        
        return answer, images

def display_image_data(images):
    """Display the images returned in the response"""
    if not images:
        st.info("No images found in the response.")
        return
    
    st.subheader(f"Images ({len(images)})")
    
    cols = st.columns(min(len(images), 3))  # Create up to 3 columns
    
    for i, img in enumerate(images):
        col = cols[i % 3]  # Distribute images across columns
        
        with col:
            st.markdown(f"**Image {i+1}: {img.get('filename', '')}**")
            
            # Get the base64 data
            base64_data = img.get('base64_data', '')
            
            if base64_data:
                try:
                    # Display the image
                    st.image(base64_data, caption=img.get('filename', ''), use_column_width=True)
                    
                    # Add download button
                    st.download_button(
                        label="Download Image",
                        data=base64.b64decode(base64_data.split(",")[1] if "," in base64_data else base64_data),
                        file_name=img.get('filename', 'image.jpg'),
                        mime=img.get('mime_type', 'image/jpeg')
                    )
                except Exception as e:
                    st.error(f"Error displaying image: {e}")
            else:
                st.warning("No image data available")

def main():
    """Main Streamlit application"""
    st.title("RAG Chatbot API Tester")
    st.markdown("This application allows you to test the RAG Document Chatbot API.")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select a function:",
        ["Chat", "Upload Document", "Upload Image", "Process Image URL", "Clear Database"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("## API Information")
    st.sidebar.markdown(f"Base URL: `{BASE_URL}`")
    
    # Check API connectivity
    try:
        requests.get(f"{BASE_URL}/")
        st.sidebar.success("✅ API is online")
    except:
        st.sidebar.error("❌ API is offline")
    
    # Display different pages based on selection
    if page == "Chat":
        st.header("Chat with the Document Bot")
        
        query = st.text_area("Enter your query:", height=100)
        
        if st.button("Send Query"):
            if query:
                answer, images = chat(query)
                
                st.markdown("### Response:")
                st.markdown(answer)
                
                # Display images if any
                display_image_data(images)
            else:
                st.warning("Please enter a query first.")
                
    elif page == "Upload Document":
        st.header("Upload Document")
        
        uploaded_file = st.file_uploader("Choose a document", type=["pdf", "doc", "docx", "ppt", "pptx", "txt", "md", "html", "rtf", "odt", "xls", "xlsx"])
        
        if st.button("Upload"):
            if uploaded_file:
                upload_document(uploaded_file)
            else:
                st.warning("Please select a file first.")
                
    elif page == "Upload Image":
        st.header("Upload Image")
        
        uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "gif", "bmp", "webp"])
        
        # Preview the image if uploaded
        if uploaded_file:
            st.image(uploaded_file, caption="Preview", use_column_width=True)
        
        if st.button("Upload"):
            if uploaded_file:
                upload_image(uploaded_file)
            else:
                st.warning("Please select an image first.")
    
    elif page == "Process Image URL":
        st.header("Process Image from URL")
        
        image_url = st.text_input("Enter image URL or local path:")
        
        # Show preview if it's a URL
        if image_url and image_url.startswith(('http://', 'https://')):
            try:
                response = requests.get(image_url)
                image = Image.open(BytesIO(response.content))
                st.image(image, caption="Preview from URL", use_column_width=True)
            except:
                st.warning("Unable to preview the image from the provided URL.")
        
        if st.button("Process"):
            if image_url:
                process_image_url(image_url)
            else:
                st.warning("Please enter an image URL first.")
    
    elif page == "Clear Database":
        st.header("Clear Vector Database")
        
        st.warning("⚠️ This will remove all documents and images from the vector database!")
        
        if st.button("Clear Database", key="clear_db"):
            clear_database()

if __name__ == "__main__":
    main() 