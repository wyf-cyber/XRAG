import os
import logging
import uuid
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from typing import Optional, List, Dict
import shutil
import base64

from vectors import EmbeddingsManager, SUPPORTED_EXTENSIONS, IMAGE_EXTENSIONS, IMAGE_TEMP_DIR
from chatbot import ChatbotManager

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Document RAG API",
    description="API for RAG-based document chatbot",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Global variables
temp_pdf_dir = "temp_pdfs"
temp_md_dir = "MinerU/db_files"
temp_img_dir = "image_storage"
os.makedirs(temp_pdf_dir, exist_ok=True)
os.makedirs(IMAGE_TEMP_DIR, exist_ok=True)

# Job status tracking
job_status: Dict[str, Dict] = {}

# Initialize managers
embeddings_manager = EmbeddingsManager(
    model_name="moka-ai/m3e-base",
    device="cpu",
    encode_kwargs={"normalize_embeddings": True},
    collection_name="vector_db"
)

chatbot_manager = ChatbotManager(
    model_name="moka-ai/m3e-base",
    device="cpu",
    encode_kwargs={"normalize_embeddings": True},
    llm_model="glm-4",
    llm_temperature=0.7,
    collection_name="vector_db"
)

# Request/Response models
class MessageRequest(BaseModel):
    query: str

class ImageData(BaseModel):
    filename: str
    description: str
    mime_type: str
    base64_data: str

class MessageResponse(BaseModel):
    answer: str
    images: Optional[List[ImageData]] = None

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    message: str
    filename: Optional[str] = None
    file_type: Optional[str] = None

class ImageURLRequest(BaseModel):
    image_url: str
    image_name:str = None

@app.get("/")
async def root():
    return {"message": "Welcome to Document RAG API"}

@app.post("/clear-database", response_model=dict)
async def clear_database():
    """Clear the current vector database"""
    try:
        result = embeddings_manager.clear_database()
        # 清空临时文件夹
        folders_to_clear = [IMAGE_TEMP_DIR, temp_pdf_dir, temp_img_dir, temp_md_dir]
        for folder in folders_to_clear:
            if os.path.exists(folder):
                for filename in os.listdir(folder):
                    file_path = os.path.join(folder, filename)
                    try:
                        if os.path.isfile(file_path) or os.path.islink(file_path):
                            os.unlink(file_path)
                        elif os.path.isdir(file_path):
                            shutil.rmtree(file_path)
                    except Exception as e:
                        logger.warning(f"Failed to delete {file_path}: {e}")
        return {"status": "success", "message": result}
    except Exception as e:
        logger.error(f"Error clearing database: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear database: {str(e)}")

@app.post("/upload-document", response_model=JobStatusResponse)
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload a document and create embeddings"""
    # 获取文件扩展名并检查是否支持
    file_ext = os.path.splitext(file.filename)[-1].lower()
    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type: {file_ext}. Supported types are: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    
    try:
        # Generate a job ID
        job_id = str(uuid.uuid4())
        
        # Save the file
        file_path = os.path.join(temp_pdf_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Initialize job status
        job_status[job_id] = {
            "status": "processing",
            "message": "Document uploaded and processing started",
            "filename": file.filename,
            "file_type": "document" if file_ext not in IMAGE_EXTENSIONS else "image"
        }
        
        # Process embeddings in the background
        background_tasks.add_task(process_document, file_path, file.filename, job_id)
        
        return JobStatusResponse(
            job_id=job_id,
            status="processing", 
            message="Document uploaded and processing started", 
            filename=file.filename,
            file_type="document" if file_ext not in IMAGE_EXTENSIONS else "image"
        )
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to upload document: {str(e)}")

@app.post("/upload-image", response_model=JobStatusResponse)
async def upload_image(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload an image file and create embeddings with description"""
    # 获取文件扩展名并检查是否支持
    file_ext = os.path.splitext(file.filename)[-1].lower()
    if file_ext not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported image type: {file_ext}. Supported types are: {', '.join(IMAGE_EXTENSIONS)}"
        )
    
    try:
        # Generate a job ID
        job_id = str(uuid.uuid4())
        
        # Save the file temporarily
        file_path = os.path.join(temp_pdf_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Initialize job status
        job_status[job_id] = {
            "status": "processing",
            "message": "Image uploaded and processing started",
            "filename": file.filename,
            "file_type": "image"
        }
        
        # Process image in the background
        background_tasks.add_task(process_document, file_path, file.filename, job_id)
        
        return JobStatusResponse(
            job_id=job_id,
            status="processing", 
            message="Image uploaded and processing started", 
            filename=file.filename,
            file_type="image"
        )
    except Exception as e:
        logger.error(f"Error uploading image: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to upload image: {str(e)}")

@app.post("/process-image-url", response_model=JobStatusResponse)
async def process_image_url(background_tasks: BackgroundTasks, request: ImageURLRequest):
    """Process an image from a URL or local path"""
    try:
        import requests
        from urllib.parse import urlparse
        import shutil
        
        # Get the image URL
        image_url = request.image_url
        
        # Check if this is a local file path or a URL
        if image_url.startswith(('http://', 'https://')):
            # This is a URL - proceed with downloading
            # Parse the URL to get the filename
            parsed_url = urlparse(image_url)
            image_filename = os.path.basename(parsed_url.path)
            
            # Check if the filename has a valid extension
            file_ext = os.path.splitext(image_filename)[-1].lower()
            if not file_ext or file_ext not in IMAGE_EXTENSIONS:
                # If no valid extension, use a default one
                image_filename = f"image_{str(uuid.uuid4())[:8]}.jpg"
                file_ext = ".jpg"
            
            # Generate a job ID
            job_id = str(uuid.uuid4())
            
            # Initialize job status
            job_status[job_id] = {
                "status": "downloading",
                "message": "Downloading image from URL",
                "filename": image_filename,
                "file_type": "image"
            }
            
            # Download the image in the background
            background_tasks.add_task(download_and_process_image, image_url, image_filename, job_id)
            
            return JobStatusResponse(
                job_id=job_id,
                status="downloading", 
                message="Downloading image from URL", 
                filename=image_filename,
                file_type="image"
            )
        else:
            # This is a local file path - process directly
            # Check if file exists
            file_path = image_url
            if not os.path.exists(file_path):
                # Check if it's in the current directory
                current_dir_path = os.path.join(os.getcwd(), file_path)
                if os.path.exists(current_dir_path):
                    file_path = current_dir_path
                else:
                    raise FileNotFoundError(f"Image file not found: {file_path}")
            
            # Get filename and check extension
            image_filename = os.path.basename(file_path)
            file_ext = os.path.splitext(image_filename)[-1].lower()
            
            if file_ext not in IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image type: {file_ext}. Supported types: {', '.join(IMAGE_EXTENSIONS)}")
            
            # Generate a job ID
            job_id = str(uuid.uuid4())
            
            # Create a temporary copy of the file
            temp_file_path = os.path.join(temp_pdf_dir, f"temp_{uuid.uuid4()}{file_ext}")
            shutil.copy2(file_path, temp_file_path)
            logger.info(f"Created temporary copy of image at: {temp_file_path}")
            
            # Initialize job status
            job_status[job_id] = {
                "status": "processing",
                "message": "Processing local image file",
                "filename": image_filename,
                "file_type": "image"
            }
            
            # Process the image in the background using the temporary copy
            background_tasks.add_task(process_document, temp_file_path, image_filename, job_id)
            
            return JobStatusResponse(
                job_id=job_id,
                status="processing", 
                message="Processing local image file", 
                filename=image_filename,
                file_type="image"
            )
        
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process image: {str(e)}")

@app.get("/job-status/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get the status of a document processing job"""
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job_info = job_status[job_id]
    return JobStatusResponse(
        job_id=job_id,
        status=job_info["status"],
        message=job_info["message"],
        filename=job_info.get("filename"),
        file_type=job_info.get("file_type", "document")
    )

@app.post("/chat", response_model=MessageResponse)
async def chat(request: MessageRequest):
    """Get a response from the RAG chatbot"""
    try:
        # Get response from the chatbot
        response_data = chatbot_manager.get_response_with_images(request.query)
        
        if isinstance(response_data, tuple) and len(response_data) == 2:
            answer, images = response_data
            
            # Convert images to ImageData objects
            image_data_list = []
            for img in images:
                image_data_list.append(ImageData(
                    filename=img.get("filename", ""),
                    description=img.get("description", ""),
                    mime_type=img.get("mime_type", ""),
                    base64_data=img.get("base64_data", "")
                ))
            
            return MessageResponse(answer=answer, images=image_data_list)
        else:
            return MessageResponse(answer=response_data, images=[])
            
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate response: {str(e)}")

async def process_document(file_path: str, image_filename:str, job_id: str):
    """Process a document to create and store embeddings"""
    try:
        logger.info(f"Processing document: {file_path}")
        result = embeddings_manager.create_embeddings(file_path, image_filename)
        logger.info(f"Document processing completed: {result}")
        
        # Update job status to completed
        job_status[job_id] = {
            "status": "completed",
            "message": "Document processing successfully completed",
            "filename": os.path.basename(file_path),
            "file_type": "document" if os.path.splitext(file_path)[1].lower() not in IMAGE_EXTENSIONS else "image",
            "result": result
        }
    except Exception as e:
        error_msg = f"Error processing document: {e}"
        logger.error(error_msg)
        
        # Update job status to failed
        job_status[job_id] = {
            "status": "failed",
            "message": error_msg,
            "filename": os.path.basename(file_path),
            "file_type": "document" if os.path.splitext(file_path)[1].lower() not in IMAGE_EXTENSIONS else "image"
        }
    finally:
        # Clean up the temporary file
        # Only remove if it's in the temp directory to avoid deleting original files
        if os.path.exists(file_path) and os.path.dirname(file_path) == os.path.abspath(temp_pdf_dir):
            os.remove(file_path)
            logger.info(f"Removed temporary file: {file_path}")
        else:
            logger.info(f"Preserved original file: {file_path}")

async def download_and_process_image(image_url: str, image_filename: str, job_id: str):
    """Download an image from URL and process it"""
    import requests
    
    # Temporary file path for the downloaded image
    temp_file_path = os.path.join(temp_pdf_dir, image_filename)
    
    try:
        # Update job status
        job_status[job_id]["status"] = "downloading"
        job_status[job_id]["message"] = "Downloading image from URL"
        
        # Download the image
        response = requests.get(image_url, stream=True)
        response.raise_for_status()  # Raise an exception for HTTP errors
        
        # Save the downloaded image
        with open(temp_file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        # Update job status
        job_status[job_id]["status"] = "processing"
        job_status[job_id]["message"] = "Processing downloaded image"
        
        # Process the image
        result = embeddings_manager.create_embeddings(temp_file_path, image_filename)
        
        # Update job status to completed
        job_status[job_id] = {
            "status": "completed",
            "message": "Image processing successfully completed",
            "filename": image_filename,
            "file_type": "image",
            "result": result
        }
        
    except Exception as e:
        error_msg = f"Error downloading or processing image: {e}"
        logger.error(error_msg)
        
        # Update job status to failed
        job_status[job_id] = {
            "status": "failed",
            "message": error_msg,
            "filename": image_filename,
            "file_type": "image"
        }
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            logger.info(f"Removed temporary image file: {temp_file_path}")

if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=9881, reload=False) 