# AI Study Assistant

An AI-powered study assistant designed to help students learn more effectively.

## Features

- Ask questions based on uploaded study materials
- Summarize study materials
- Generate flashcards
- Generate practice questions
- RAG-based document retrieval
- Store and retrieve document embeddings using ChromaDB

## Project Structure

```text
.
├── app/                  # Streamlit application
├── rag/                  # RAG core and retrieval logic
├── ingestion/            # PDF processing and text preprocessing
├── cli/                  # Command-line interface
├── data/                 # Local application data and ChromaDB storage
├── tests/                # Project tests
├── .env.example          # Environment variables template
├── .gitignore            # Git ignore rules
├── .python-version       # Pinned Python version (3.11)
├── requirements.txt      # Project dependencies
├── requirements-dev.txt  # Development and testing dependencies
└── README.md             # Project documentation
```

## Requirements

- Python 3.11
- Python virtual environment (`venv`)
- OpenRouter API key

## Installation

### 1. Set Up Python Environment

Make sure Python 3.11 is installed.

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment:

**Linux / macOS:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

Verify the Python version:

```bash
python --version
```

The output should be Python 3.11.x.

### 2. Install Dependencies

Install the project dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

The project uses Streamlit for its web-based user interface.

### 1. Configure Environment Variables

Create a `.env` file in the project root based on `.env.example`:

```bash
cp .env.example .env
```

Add your OpenRouter API key to the `.env` file:

```env
OPENROUTER_API_KEY=your_api_key_here
```

**Note:** Keep your API key private and never commit your `.env` file to Git.

### 2. Install Dependencies

Activate your virtual environment and install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Start the Application

From the project root directory, run:

```bash
streamlit run app/main.py
```

The application will be available at:

```text
http://localhost:8501
```

Open this URL in your browser to access the application.

### 4. Stop the Application

Press `Ctrl + C` in the terminal to stop the Streamlit server.

## Supported File Types

The current UI supports uploading the following file types:

- Markdown (`.md`)
- Text (`.txt`)

Uploaded files are processed, converted into document chunks, and indexed in ChromaDB before they can be used for question answering.

## Testing

Development and testing dependencies are listed separately in `requirements-dev.txt`.

### 1. Install Testing Dependencies

```bash
pip install -r requirements-dev.txt
```

### 2. Run All Tests

```bash
pytest tests/ -v
```

### 3. Run Integration Tests

```bash
pytest tests/integration/ -v
```

### 4. Run Tests with Code Coverage

```bash
pytest tests/ --cov=app --cov=ingestion --cov=rag --cov-report=term-missing
```

## Team Members

- Arian
- Fatemeh
- Melika
- Arshia
- Shahrayar
