import os
import torch
import json
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv
import logging
import re
import PyPDF2
from pathlib import Path

load_dotenv()

from phi.agent import Agent
from phi.model.google import Gemini
from phi.embedder.sentence_transformer import SentenceTransformerEmbedder
from phi.knowledge.pdf import PDFReader, PDFKnowledgeBase
from phi.vectordb.lancedb import LanceDb, SearchType

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ResumeRAGService:
    def __init__(self):
        self.kb = None
        self.agent = None
        self.embedder = None
        self.raw_documents = {}  
        self.resume_directory = None
        
    def build_knowledge_base(self, resume_dir, vector_dir, recreate=False):
        try:
            if not os.path.isdir(resume_dir):
                raise Exception(f"Resume directory '{resume_dir}' not found")
            
            pdf_files = [f for f in os.listdir(resume_dir) if f.lower().endswith('.pdf')]
            if not pdf_files:
                raise Exception(f"No PDF files found in '{resume_dir}'")
            
            self.resume_directory = resume_dir
            logger.info(f"Found {len(pdf_files)} PDF files in {resume_dir}")
            
            self._load_raw_documents(resume_dir)
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {device}")
            
            self.embedder = SentenceTransformerEmbedder(
                model_name="BAAI/bge-base-en-v1.5",
                device=device,
            )
            
            reader = PDFReader(
                chunk=True, 
                chunk_size=1024,   
                chunk_overlap=100, 
                clean_text=True
            )
            
            vector_db = LanceDb(
                table_name="resumes",
                uri=vector_dir,
                search_type=SearchType.vector,
                embedder=self.embedder,
            )
            
            self.kb = PDFKnowledgeBase(
                path=resume_dir,
                reader=reader,
                vector_db=vector_db,
                num_documents=100,
            )
            
            logger.info("Loading knowledge base...")
            self.kb.load(recreate=recreate)
            logger.info("Knowledge base loaded successfully")
            
            test_results = self.kb.search("candidate", num_documents=20)
            logger.info(f"Test search returned {len(test_results)} results")
            logger.info(f"Raw documents loaded: {len(self.raw_documents)}")
            
            self.agent = Agent(
                name="Resume-RAG-Agent",
                model=Gemini(id="gemini-2.0-flash-exp"),
                knowledge=self.kb,
                instructions=[
                    "You are an expert HR assistant specializing in resume analysis.",
                    "When provided with candidate information, format it clearly.",
                    "List ALL candidates provided in the data.",
                    "Use the format: '• **Candidate Name (Filename):** Brief description'",
                    "Include all candidates without exception.",
                    "The Condition must be satisified",
                ],
                markdown=True,
                show_tool_calls=False,
                debug_mode=False,
            )
            
            return True, f"Knowledge base built successfully with {len(pdf_files)} resumes. Raw documents: {len(self.raw_documents)}"
            
        except Exception as e:
            logger.error(f"Error building knowledge base: {str(e)}")
            self.kb = None
            self.agent = None
            return False, str(e)
    
    def _load_raw_documents(self, resume_dir):
        """Load raw PDF content for direct text search"""
        self.raw_documents = {}
        
        for filename in os.listdir(resume_dir):
            if filename.lower().endswith('.pdf'):
                filepath = os.path.join(resume_dir, filename)
                try:
                    with open(filepath, 'rb') as file:
                        pdf_reader = PyPDF2.PdfReader(file)
                        text = ""
                        for page in pdf_reader.pages:
                            text += page.extract_text() + "\n"
                        
                        if text.strip():
                            self.raw_documents[filename] = {
                                'content': text,
                                'filepath': filepath,
                                'candidate_name': filename.replace('.pdf', '').replace('_', ' ').replace('-', ' ').title()
                            }
                            logger.info(f"Loaded raw document: {filename} ({len(text)} chars)")
                except Exception as e:
                    logger.warning(f"Could not load {filename}: {str(e)}")
        
        logger.info(f"Loaded {len(self.raw_documents)} raw documents")
    
    def direct_skill_search(self, skill_name):
        """Direct text search through all raw documents"""
        if not self.raw_documents:
            return []
        
        candidates_found = []
        skill_lower = skill_name.lower()
        
        patterns = [
            rf'\b{re.escape(skill_lower)}\b',  
            rf'{re.escape(skill_lower)}',     
            rf'programming.*{re.escape(skill_lower)}',  
            rf'{re.escape(skill_lower)}.*programming', 
            rf'languages?.*{re.escape(skill_lower)}', 
            rf'skills?.*{re.escape(skill_lower)}',      
        ]
        
        for filename, doc_data in self.raw_documents.items():
            content = doc_data['content']
            content_lower = content.lower()
            
            skill_found = False
            contexts = []
            
            for pattern in patterns:
                matches = re.finditer(pattern, content_lower)
                for match in matches:
                    skill_found = True
                    start = max(0, match.start() - 100)
                    end = min(len(content), match.end() + 100)
                    context = content[start:end].strip()
                    contexts.append(f"...{context}...")
                    
                    if len(contexts) >= 3:  
                        break
                if skill_found:
                    break
            
            if skill_found:
                candidates_found.append({
                    'filename': filename,
                    'candidate_name': doc_data['candidate_name'],
                    'content': content,
                    'skill_contexts': contexts,
                    'relevance_score': 1.0 if any(skill_lower in ctx.lower() for ctx in contexts) else 0.8
                })
        
        logger.info(f"Direct search for '{skill_name}' found {len(candidates_found)} candidates")
        return candidates_found
    
    def vector_skill_search(self, skill_name, max_results=100):
        """Vector search through knowledge base"""
        if not self.kb:
            return []
        
        search_terms = [
            skill_name,
            f"{skill_name} programming",
            f"programming {skill_name}",
            f"{skill_name} language",
            f"skills {skill_name}",
            f"experience {skill_name}",
            f"knowledge {skill_name}"
        ]
        
        all_results = []
        seen_chunks = set()
        
        for term in search_terms:
            try:
                results = self.kb.search(term, num_documents=max_results)
                for result in results:
                    chunk_id = str(result)[:200]  
                    if chunk_id not in seen_chunks:
                        seen_chunks.add(chunk_id)
                        all_results.append(result)
            except Exception as e:
                logger.warning(f"Vector search error for '{term}': {str(e)}")
        
        return all_results
    
    def combine_search_results(self, direct_results, vector_results, skill_name):
        """Combine direct and vector search results"""
        combined_candidates = {}
        
        for candidate in direct_results:
            name = candidate['candidate_name']
            combined_candidates[name] = {
                'name': name,
                'filename': candidate['filename'],
                'content': candidate['content'][:1500],
                'skill_contexts': candidate['skill_contexts'],
                'relevance_score': candidate['relevance_score'],
                'source': 'direct_search',
                'verified': True
            }
        
        for result in vector_results:
            try:
                filename = self._extract_filename(result)
                content = self._extract_content(result)
                candidate_name = filename.replace('.pdf', '').replace('_', ' ').replace('-', ' ').title()
                
                if candidate_name not in combined_candidates:
                    # Verify skill is actually in content
                    if skill_name.lower() in content.lower():
                        contexts = self._extract_skill_context(content, skill_name)
                        combined_candidates[candidate_name] = {
                            'name': candidate_name,
                            'filename': filename,
                            'content': content[:1500],
                            'skill_contexts': contexts,
                            'relevance_score': self._extract_relevance_score(result),
                            'source': 'vector_search',
                            'verified': True
                        }
            except Exception as e:
                logger.warning(f"Error processing vector result: {str(e)}")
        
        return list(combined_candidates.values())
    
    def query_all_candidates(self, user_query):
        if not self.agent:
            return False, "Knowledge base not initialized. Please build it first.", []
        
        try:
            logger.info(f"Processing query for ALL candidates: {user_query}")
            
            skill_keywords = ['python', 'java', 'javascript', 'c++', 'c#', 'php', 'ruby', 'go', 'kotlin', 'swift', 'scala', 'r', 'matlab', 'sql', 'html', 'css', 'react', 'angular', 'vue', 'node.js', 'django', 'flask', 'spring', 'machine learning', 'data science', 'artificial intelligence', 'deep learning', 'tensorflow', 'pytorch', 'docker', 'kubernetes', 'aws', 'azure', 'gcp']
            
            detected_skill = None
            query_lower = user_query.lower()
            for skill in skill_keywords:
                if skill in query_lower:
                    detected_skill = skill
                    break
            
            if not detected_skill:
                detected_skill = "programming"
            
            logger.info(f"Searching for skill: {detected_skill}")
            
            direct_results = self.direct_skill_search(detected_skill)
            vector_results = self.vector_skill_search(detected_skill)
            
            all_candidates = self.combine_search_results(direct_results, vector_results, detected_skill)
            
            if not all_candidates:
                return False, f"No candidates found with '{detected_skill}' skill.", []
            
            all_candidates.sort(key=lambda x: x['relevance_score'], reverse=True)
            
            ai_prompt = f"""
            Found {len(all_candidates)} candidates with {detected_skill} skills:
            
            """
            
            for i, candidate in enumerate(all_candidates, 1):
                ai_prompt += f"{i}. **{candidate['name']} ({candidate['filename']}):** "
                if candidate['skill_contexts']:
                    ai_prompt += f"'{candidate['skill_contexts'][0]}'\n"
                else:
                    ai_prompt += f"Has {detected_skill} mentioned in resume\n"
            
            ai_prompt += f"\nPlease format this as a clean list of all {len(all_candidates)} candidates."
            
            response = self.agent.run(ai_prompt, stream=False)
            ai_response = response.content if hasattr(response, "content") else str(response)
            
            logger.info(f"Found {len(all_candidates)} total candidates")
            
            return True, ai_response, all_candidates
            
        except Exception as e:
            logger.error(f"Error in query_all_candidates: {str(e)}")
            return False, str(e), []
    
    def _extract_filename(self, result):
        """Extract filename from result object"""
        if hasattr(result, 'metadata') and result.metadata:
            return result.metadata.get('file_name', 'Unknown')
        elif hasattr(result, 'meta_data') and result.meta_data:
            return result.meta_data.get('file_name', 'Unknown')
        elif hasattr(result, 'document') and hasattr(result.document, 'meta_data'):
            return result.document.meta_data.get('file_name', 'Unknown')
        else:
            return f"Resume_Unknown.pdf"
    
    def _extract_content(self, result):
        """Extract content from result object"""
        if hasattr(result, 'content'):
            return result.content
        elif hasattr(result, 'text'):
            return result.text
        elif hasattr(result, 'document') and hasattr(result.document, 'content'):
            return result.document.content
        else:
            return str(result)
    
    def _extract_relevance_score(self, result):
        """Extract relevance score from result object"""
        if hasattr(result, 'score'):
            return max(0.0, min(1.0, result.score))
        elif hasattr(result, 'distance'):
            return max(0.0, min(1.0, 1.0 - result.distance))
        else:
            return 0.5
    
    def _extract_skill_context(self, content, skill_name, context_chars=150):
        """Extract context around where the skill is mentioned"""
        try:
            content_lower = content.lower()
            skill_lower = skill_name.lower()
            
            contexts = []
            start = 0
            max_contexts = 2
            
            while len(contexts) < max_contexts:
                pos = content_lower.find(skill_lower, start)
                if pos == -1:
                    break
                
                context_start = max(0, pos - context_chars)
                context_end = min(len(content), pos + len(skill_name) + context_chars)
                context = content[context_start:context_end].strip()
                context = re.sub(r'\s+', ' ', context)
                
                if context and len(context) > 10:
                    contexts.append(f"...{context}...")
                
                start = pos + 1
            
            return contexts if contexts else [f"'{skill_name}' mentioned in resume"]
            
        except Exception:
            return [f"'{skill_name}' found in document"]
    
    def query_with_details(self, user_query):
        return self.query_all_candidates(user_query)
    
    def query(self, user_query):
        success, ai_response, resume_details = self.query_all_candidates(user_query)
        return success, ai_response

rag_service = ResumeRAGService()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/build', methods=['POST'])
def build_knowledge_base():
    try:
        data = request.json
        resume_dir = data.get('resume_dir', './resume')
        vector_dir = data.get('vector_dir', './vector_store')
        recreate = data.get('recreate', False)
        
        success, message = rag_service.build_knowledge_base(resume_dir, vector_dir, recreate)
        
        return jsonify({
            'success': success,
            'message': message
        })
    except Exception as e:
        logger.error(f"Build endpoint error: {str(e)}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/query', methods=['POST'])
def query_resumes():
    try:
        data = request.json
        user_query = data.get('query', '').strip()
        
        if not user_query:
            return jsonify({
                'success': False,
                'message': 'Query cannot be empty'
            }), 400
        
        success, ai_response, resume_details = rag_service.query_all_candidates(user_query)
        
        return jsonify({
            'success': success,
            'ai_response': ai_response if success else None,
            'resume_details': resume_details if success else [],
            'message': ai_response if not success else None,
            'total_candidates': len(resume_details) if success else 0,
            'search_method': 'direct_and_vector'
        })
    except Exception as e:
        logger.error(f"Query endpoint error: {str(e)}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/list-all-files', methods=['GET'])
def list_all_files():
    """New endpoint to list all PDF files in the resume directory"""
    try:
        if not rag_service.resume_directory:
            return jsonify({
                'success': False,
                'message': 'No resume directory set. Please build knowledge base first.'
            })
        
        pdf_files = []
        if os.path.exists(rag_service.resume_directory):
            for filename in os.listdir(rag_service.resume_directory):
                if filename.lower().endswith('.pdf'):
                    filepath = os.path.join(rag_service.resume_directory, filename)
                    candidate_name = filename.replace('.pdf', '').replace('_', ' ').replace('-', ' ').title()
                    
                    # Check if file is in raw documents
                    loaded = filename in rag_service.raw_documents
                    content_length = len(rag_service.raw_documents[filename]['content']) if loaded else 0
                    
                    pdf_files.append({
                        'filename': filename,
                        'candidate_name': candidate_name,
                        'filepath': filepath,
                        'loaded': loaded,
                        'content_length': content_length
                    })
        
        return jsonify({
            'success': True,
            'directory': rag_service.resume_directory,
            'total_files': len(pdf_files),
            'files': pdf_files
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        })

@app.route('/api/direct-search', methods=['POST'])
def direct_search():
    """Direct text search endpoint for testing"""
    try:
        data = request.json
        skill = data.get('skill', '').strip()
        
        if not skill:
            return jsonify({
                'success': False,
                'message': 'Skill parameter required'
            })
        
        if not rag_service.raw_documents:
            return jsonify({
                'success': False,
                'message': 'Raw documents not loaded. Please build knowledge base first.'
            })
        
        results = rag_service.direct_skill_search(skill)
        
        return jsonify({
            'success': True,
            'skill_searched': skill,
            'total_documents': len(rag_service.raw_documents),
            'candidates_found': len(results),
            'results': results
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        })

@app.route('/api/status')
def get_status():
    return jsonify({
        'kb_ready': rag_service.kb is not None,
        'agent_ready': rag_service.agent is not None,
        'cuda_available': torch.cuda.is_available(),
        'raw_documents_loaded': len(rag_service.raw_documents) if rag_service.raw_documents else 0,
        'resume_directory': rag_service.resume_directory
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
