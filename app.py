"""
Flask Web Application for RAG PDF Chat

This provides a simple web interface for:
- Uploading PDF documents
- Asking questions
- Viewing answers with sources
"""

import os
import logging
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
import config
from src.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = config.MAX_UPLOAD_SIZE
app.config['UPLOAD_FOLDER'] = str(config.UPLOADS_DIR)

# Initialize RAG pipeline
logger.info("Initializing RAG pipeline...")
pipeline = RAGPipeline()

# HTML template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>RAG PDF Chat</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        .content {
            display: grid;
            grid-template-columns: 1fr 2fr;
            gap: 20px;
            padding: 30px;
        }
        .sidebar {
            border-right: 2px solid #f0f0f0;
            padding-right: 20px;
        }
        .main-area {
            padding-left: 20px;
        }
        .section {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .section h2 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.3em;
        }
        .upload-area {
            border: 2px dashed #667eea;
            padding: 30px;
            text-align: center;
            border-radius: 10px;
            cursor: pointer;
            transition: all 0.3s;
        }
        .upload-area:hover {
            background: #f0f0ff;
            border-color: #764ba2;
        }
        .upload-area input[type="file"] {
            display: none;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 25px;
            cursor: pointer;
            font-size: 1em;
            font-weight: bold;
            transition: transform 0.2s;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        #chat-input {
            width: 100%;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 1em;
            margin-bottom: 10px;
            transition: border-color 0.3s;
        }
        #chat-input:focus {
            outline: none;
            border-color: #667eea;
        }
        .chat-messages {
            max-height: 500px;
            overflow-y: auto;
            padding: 20px;
            background: white;
            border-radius: 10px;
        }
        .message {
            margin-bottom: 20px;
            animation: slideIn 0.3s;
        }
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .message.question {
            text-align: right;
        }
        .message.answer {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 10px;
            border-left: 4px solid #667eea;
        }
        .message-text {
            font-size: 1.1em;
            line-height: 1.6;
        }
        .question .message-text {
            background: #667eea;
            color: white;
            display: inline-block;
            padding: 10px 20px;
            border-radius: 20px;
        }
        .sources {
            margin-top: 15px;
            font-size: 0.9em;
            color: #666;
        }
        .source-item {
            background: white;
            padding: 10px;
            margin: 5px 0;
            border-radius: 5px;
            border-left: 3px solid #764ba2;
        }
        .stats {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
            margin-top: 10px;
        }
        .stat-item {
            background: white;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }
        .stat-label {
            font-size: 0.9em;
            color: #666;
            margin-top: 5px;
        }
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #667eea;
            border-radius: 50%;
            width: 30px;
            height: 30px;
            animation: spin 1s linear infinite;
            display: inline-block;
            margin-left: 10px;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .doc-list {
            list-style: none;
        }
        .doc-item {
            background: white;
            padding: 10px;
            margin: 5px 0;
            border-radius: 5px;
            display: flex;
            align-items: center;
        }
        .doc-item:before {
            content: "📄";
            margin-right: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 RAG PDF Chat</h1>
            <p>Upload a PDF and ask questions about its content</p>
        </div>
        
        <div class="content">
            <div class="sidebar">
                <div class="section">
                    <h2>📤 Upload PDF</h2>
                    <div class="upload-area" onclick="document.getElementById('file-input').click()">
                        <input type="file" id="file-input" accept=".pdf" onchange="uploadPDF()">
                        <p>📁 Click to select PDF</p>
                        <p style="font-size: 0.9em; color: #888; margin-top: 10px;">Max size: 50MB</p>
                    </div>
                    <div id="upload-status" style="margin-top: 15px; text-align: center;"></div>
                </div>
                
                <div class="section">
                    <h2>📊 Statistics</h2>
                    <div class="stats">
                        <div class="stat-item">
                            <div class="stat-value" id="stat-docs">0</div>
                            <div class="stat-label">Documents</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" id="stat-chunks">0</div>
                            <div class="stat-label">Chunks</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📚 Indexed Documents</h2>
                    <ul class="doc-list" id="doc-list"></ul>
                </div>
            </div>
            
            <div class="main-area">
                <div class="section">
                    <h2>💬 Chat</h2>
                    <div class="chat-messages" id="chat-messages">
                        <p style="text-align: center; color: #888;">Upload a PDF and start asking questions!</p>
                    </div>
                </div>
                
                <div class="section">
                    <input type="text" id="chat-input" placeholder="Ask a question..." onkeypress="if(event.key==='Enter') askQuestion()">
                    <button class="btn" onclick="askQuestion()">Send Question</button>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // Load stats on page load
        loadStats();
        
        function uploadPDF() {
            const fileInput = document.getElementById('file-input');
            const file = fileInput.files[0];
            if (!file) return;
            
            const formData = new FormData();
            formData.append('pdf', file);
            
            const statusDiv = document.getElementById('upload-status');
            statusDiv.innerHTML = '<div class="spinner"></div> Uploading and indexing...';
            
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    statusDiv.innerHTML = `<p style="color: red;">❌ ${data.error}</p>`;
                } else {
                    statusDiv.innerHTML = `<p style="color: green;">✅ Indexed ${data.chunks} chunks from ${data.pages} pages</p>`;
                    loadStats();
                }
            })
            .catch(error => {
                statusDiv.innerHTML = `<p style="color: red;">❌ Upload failed</p>`;
            });
        }
        
        function askQuestion() {
            const input = document.getElementById('chat-input');
            const question = input.value.trim();
            if (!question) return;
            
            const chatDiv = document.getElementById('chat-messages');
            
            // Clear welcome message
            if (chatDiv.innerHTML.includes('Upload a PDF')) {
                chatDiv.innerHTML = '';
            }
            
            // Add question
            chatDiv.innerHTML += `
                <div class="message question">
                    <div class="message-text">${question}</div>
                </div>
            `;
            
            // Add loading indicator
            chatDiv.innerHTML += `
                <div class="message answer" id="loading">
                    <div class="spinner"></div> Thinking...
                </div>
            `;
            chatDiv.scrollTop = chatDiv.scrollHeight;
            
            input.value = '';
            
            fetch('/query', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({question: question})
            })
            .then(response => response.json())
            .then(data => {
                document.getElementById('loading').remove();
                
                let sourcesHTML = '';
                if (data.sources && data.sources.length > 0) {
                    sourcesHTML = '<div class="sources"><strong>Sources:</strong>';
                    data.sources.forEach((source, i) => {
                        sourcesHTML += `
                            <div class="source-item">
                                📄 ${source.filename}, Page ${source.page} (Relevance: ${(source.relevance * 100).toFixed(0)}%)
                            </div>
                        `;
                    });
                    sourcesHTML += '</div>';
                }
                
                chatDiv.innerHTML += `
                    <div class="message answer">
                        <div class="message-text">${data.answer}</div>
                        ${sourcesHTML}
                    </div>
                `;
                chatDiv.scrollTop = chatDiv.scrollHeight;
            })
            .catch(error => {
                document.getElementById('loading').remove();
                chatDiv.innerHTML += `
                    <div class="message answer">
                        <div class="message-text" style="color: red;">Error: ${error}</div>
                    </div>
                `;
            });
        }
        
        function loadStats() {
            fetch('/stats')
            .then(response => response.json())
            .then(data => {
                document.getElementById('stat-docs').textContent = data.documents || 0;
                document.getElementById('stat-chunks').textContent = data.total_vectors || 0;
                
                const docList = document.getElementById('doc-list');
                if (data.document_list && data.document_list.length > 0) {
                    docList.innerHTML = data.document_list.map(doc => 
                        `<li class="doc-item">${doc}</li>`
                    ).join('');
                } else {
                    docList.innerHTML = '<li style="color: #888; text-align: center;">No documents yet</li>';
                }
            });
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Serve the main page."""
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload', methods=['POST'])
def upload_pdf():
    """Handle PDF upload and indexing."""
    try:
        if 'pdf' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['pdf']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.pdf'):
            return jsonify({'error': 'File must be a PDF'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Index the PDF
        logger.info(f"Indexing PDF: {filename}")
        stats = pipeline.index_pdf(filepath)
        
        return jsonify(stats)
    
    except Exception as e:
        logger.error(f"Error uploading PDF: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/query', methods=['POST'])
def query():
    """Handle question answering."""
    try:
        data = request.json
        question = data.get('question', '')
        
        if not question:
            return jsonify({'error': 'No question provided'}), 400
        
        # Query the pipeline
        logger.info(f"Query: {question}")
        result = pipeline.query(question)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def stats():
    """Get system statistics."""
    try:
        stats = pipeline.get_stats()
        docs = pipeline.list_documents()
        
        return jsonify({
            'total_vectors': stats['total_vectors'],
            'documents': len(docs),
            'document_list': docs
        })
    
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    logger.info(f"Starting Flask app on {config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG
    )
