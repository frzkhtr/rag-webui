import langchain
from langchain_community.document_loaders import PyPDFDirectoryLoader, UnstructuredMarkdownLoader, JSONLoader
from langchain_community.document_loaders import WhatsAppChatLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language, CharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_openrouter import ChatOpenRouter
import yaml
# from langchain_community.embeddings import OpenRouterEmbeddings
from langchain_community.llms import Anthropic
from langchain_chroma import Chroma
import chromadb
import random
import os
from dotenv import load_dotenv
import time
from pathlib import Path
from collections import defaultdict

load_dotenv()


class DocumentReader:
    def __init__(self):
        self.language_set = {
            ".txt": "text_file", 
            ".yml": "YAML", 
            ".json": "JSON", 
            ".md": "markdown", 
            ".sh": "script", 
            ".sql": "SQL"
        }
    
    def load_document(self, upload_type, file):
        if upload_type.lower() == 'pdf directory':
            return self.read_dir(file)
        elif upload_type.lower() == 'whatsapp':
            return self.read_whatsapp_chat(file)
        elif upload_type.lower() == 'source code':
            return self.read_source_code(file)
        

    ## Lets Read the document
    def read_dir(self, directory):
        file_loader=PyPDFDirectoryLoader(directory)
        documents=file_loader.load()
        total_docs = set([x.metadata['source'] for x in documents])
        print(f"Total {len(total_docs)} document/s uploaded")
        return documents

    def read_whatsapp_chat(self, file):
        loader = WhatsAppChatLoader(file)
        chat = loader.load()
        return chat

    def get_unstructured_document(self, file):
        if type(file) == list:
            pass
        else:
            file = [file]
        
        loader = UnstructuredLoader(self, file)
        docs = loader.load()
        return docs

    def lazy_load(self, file_path):
        file_name, language, ext = str(file_path), self.language_set[file_path.suffix.lower()], file_path.suffix.lower()
        with open(file_name, "r") as f:
            try:
                # YAML files
                if ext in [".yml", ".yaml"]:

                    with open(file_name, "r", encoding="utf-8") as f:
                        content = yaml.safe_load(f)

                    page_content = yaml.dump(content, sort_keys=False)

                # Text-based files
                elif ext in [".txt", ".md", ".sh", ".sql"]:

                    with open(file_name, "r", encoding="utf-8") as f:
                        page_content = f.read()

                else:
                    raise ValueError(f"Unsupported file type: {ext}")

                yield Document(
                    page_content=page_content,
                    metadata={
                        "source": file_name,
                        "language": language
                    }
                )

            except Exception as e:
                print(f"Error loading {file_name}: {e}")
    
    def read_json(self, file_path):
        json_docs = []
        try:
            loader = JSONLoader(
                file_path=file_path,
                jq_schema=".Resources | to_entries[] | {name: .key, type: .value.Type, properties: .value.Properties} | tostring",
                text_content=True,
            )
            json_docs = loader.load()
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
        return json_docs

    def read_source_code(self, directory, language_extension: 'list'=[".py"]):
        docs = []
        base_path = Path(directory)

        # Get all folders recursively
        folders = [f for f in base_path.rglob("*") if f.is_dir()]

        folders = [str(f) for f in folders]
        for file_path in folders:
            loader = GenericLoader.from_filesystem(
                file_path,
                glob="*",
                suffixes=language_extension,
                parser=LanguageParser(),
            )
            docs += loader.load()

        all_text_files = [
            f
            for f in base_path.rglob("*")
            if f.is_file() and f.suffix.lower() in [".txt", ".yml", ".md", ".sh", ".sql"]
        ]
        all_json = [
            f
            for f in base_path.rglob("*")
            if f.is_file() and f.suffix.lower() in [".json"]
        ]
        for f in all_text_files:
            docs += self.lazy_load(f)
        for f in all_json:
            docs += self.read_json(str(f))
        return docs

class EmbeddingManager:
    def __init__(self, model: 'str' = "text-embedding-3-small", openai_api_key=os.environ['OPENROUTER_API_KEY'], 
                    openai_api_base="https://openrouter.ai/api/v1", chroma_host= "localhost", chroma_port= 9193,
                    chroma_api_key = os.environ['CHROMA_API_KEY'], chunk_size = 1500, chunk_overlap=300, batch_size=800):
        self.model = model
        self.openai_api_key=openai_api_key
        self.openai_api_base=openai_api_base
        self.chroma_host = chroma_host
        self.chroma_port = chroma_port
        self.chroma_api_key = chroma_api_key
        self.chunk_size = chunk_size
        self.chunk_overlap=chunk_overlap
        self.batch_size=800
        print(f"[INFO] Loaded embedding model: {model}")


    def init(self):
        self.embedding = OpenAIEmbeddings(
                model=self.model, # Or any model on OpenRouter
                openai_api_key=self.openai_api_key,
                openai_api_base=self.openai_api_base)
        print(f"[INFO] Initialized the Embedding Model")
        self.chroma_client = chromadb.HttpClient(
                host=self.chroma_host,       # your server's hostname or IP
                port=self.chroma_port,
                headers={"X-Api-Key": self.chroma_api_key},
            )
        print(f"[INFO] Initialized the chromaDB")

    def create_chromadb_vector_store(self, collection_name = "example_collection", metric = "cosine"):
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embedding,
            client=self.chroma_client,
            collection_metadata={"hnsw:space": metric}
        )
        print(f"[INFO] Initialized Vector Store. collection name: {collection_name}")

    def add_docs_to_vector_store(self, docs, chunk = False):
        start = time.time()
        if chunk:
            chunked_docs = docs
        else:
            chunked_docs = self.chunk_data(docs)
        # Add in batches to avoid Chroma's max batch size limit
        for i in range(0, len(chunked_docs), self.batch_size):
            batch = chunked_docs[i:i + self.batch_size]
            self.vector_store.add_documents(batch)
            print(f"[INFO] Added batch {i//self.batch_size + 1} ({len(batch)} chunks)")
        end = time.time()
        time_diff = end-start
        print(f"[INFO] Added {len(docs)} to Vector Store. Time taken: {time_diff:.2f} s.")

    def chunk_data(self, docs, code = False):
        if code:
            language_config = {
                "python": ((".py",), Language.PYTHON),
                "js": ((".js",), Language.JS),
                "cpp": ((".cpp",), Language.CPP),
                "go": ((".go",), Language.GO),
                "java": ((".java",), Language.JAVA),
                "kotlin": ((".kt",), Language.KOTLIN),
                "ts": ((".ts",), Language.TS),
                "php": ((".php",), Language.PHP),
                "proto": ((".proto",), Language.PROTO),
                "r": ((".r",), Language.R),
                "rst": ((".rst",), Language.RST),
                "ruby": ((".rb",), Language.RUBY),
                "rust": ((".rs",), Language.RUST),
                "scala": ((".scala",), Language.SCALA),
                "swift": ((".swift",), Language.SWIFT),
                "markdown": ((".md",), Language.MARKDOWN),
                "latex": ((".tex",), Language.LATEX),
                "html": ((".html", ".htm"), Language.HTML),
                "sol": ((".sol",), Language.SOL),
                "csharp": ((".cs",), Language.CSHARP),
                "cobol": ((".cob", ".cbl"), Language.COBOL),
                "c": ((".c",), Language.C),
                "lua": ((".lua",), Language.LUA),
                "haskell": ((".hs",), Language.HASKELL),
                "elixir": ((".ex",), Language.ELIXIR),
                "powershell": ((".ps1", ".psm1"), Language.POWERSHELL),
                "visualbasic6": ((".vb",), Language.VISUALBASIC6),
            }

            # Separate docs by language
            docs_by_language = defaultdict(list)
            other_docs = []

            for doc in docs:
                source = doc.metadata.get("source", "").lower()
                matched = False

                for lang_name, (extensions, _) in language_config.items():
                    if source.endswith(extensions):
                        docs_by_language[lang_name].append(doc)
                        matched = True
                        break

                if not matched:
                    other_docs.append(doc)

            # Create splitters
            splitters = {
                lang_name: RecursiveCharacterTextSplitter.from_language(
                    language=lang_enum,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap
                )
                for lang_name, (_, lang_enum) in language_config.items()
            }

            # Generic splitter
            generic_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size // 2,
                chunk_overlap=self.chunk_overlap // 2
            )

            # Split documents
            doc = []

            for lang_name, splitter in splitters.items():
                lang_docs = docs_by_language[lang_name]

                if lang_docs:
                    doc.extend(splitter.split_documents(lang_docs))

            doc.extend(generic_splitter.split_documents(other_docs))
        else:
            text_splitter=RecursiveCharacterTextSplitter(chunk_size=self.chunk_size,chunk_overlap=self.chunk_overlap,length_function=len, separators=["\n\n", "\n", " ", ""])
            doc=text_splitter.split_documents(docs)
        print(f"{len(docs)} documents get chunked into {len(doc)} chunk")
        return doc

class RAGpipeline:
    def __init__(self,llm_model = "openrouter/auto" ,model: 'str' = "text-embedding-3-small", openai_api_key=os.environ['OPENROUTER_API_KEY'], 
                    openai_api_base="https://openrouter.ai/api/v1", chroma_host= "localhost", chroma_port= 9193,
                    chroma_api_key = os.environ['CHROMA_API_KEY'], batch_size=800, chunk_size=1500, chunk_overlap=300, score_threshold = 0.4):
        self.model = model
        self.openai_api_key = openai_api_key
        self.openai_api_base = openai_api_base
        self.chroma_host = chroma_host
        self.chroma_port = chroma_port
        self.chroma_api_key = chroma_api_key
        self.batch_size = batch_size
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.llm = ChatOpenRouter(
            model_name="openrouter/auto",
            temperature = 0.5
        )
        self.chain = load_qa_chain(self.llm,chain_type="stuff")
        self.score_threshold = score_threshold
        print(f"[INFO] RAG initialized")
        
        self.embedding_manager = EmbeddingManager(chroma_host=self.chroma_host, model = self.model, openai_api_key=self.openai_api_key, 
                    openai_api_base=self.openai_api_base, chroma_port= self.chroma_port,
                    chroma_api_key = self.chroma_api_key, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap, batch_size=self.batch_size)
        self.embedding_manager.init()

        self.document_reader = DocumentReader()

    def select_or_created_vector_store(self, upload, upload_type, vector_store_type):
        if vector_store_type.lower() == 'create': 
            docs = self.document_reader.load_document(file = upload, upload_type=upload_type)
            print(f"[INFO] File/s loaded")
            self.embedding_manager.create_chromadb_vector_store(collection_name=self.collection)

            self.embedding_manager.add_docs_to_vector_store(docs, chunk=False)
        else:
            self.embedding_manager.create_chromadb_vector_store(collection_name=self.collection)

        self.retriever = self.embedding_manager.vector_store.as_retriever(search_type="similarity_score_threshold", search_kwargs={"score_threshold": self.score_threshold})

    ## Search answers from VectorDB
    def retrieve_answers(self,query):
        self.retriever = self.embedding_manager.vector_store.as_retriever(search_type="similarity_score_threshold", search_kwargs={"score_threshold": self.score_threshold})
        doc_search=self.retriever.invoke(query)
        print(doc_search)
        response=self.chain.run(input_documents=doc_search,question=query)
        return response
    
    def get_all_collections(self):
        client = chromadb.HttpClient(
            host=self.chroma_host,
            port=self.chroma_port,
            headers={"X-Api-Key": self.chroma_api_key},
        )

        # List all collections
        collections = client.list_collections()
        # print(collections)
        return collections
        
    def initialize_collection(self, collection_name):
        self.collection = collection_name
        self.embedding_manager.create_chromadb_vector_store(collection_name=self.collection)
        self.collection_ready = True

    def upload_data(self,upload, upload_type):
        docs = self.document_reader.load_document(file = upload, upload_type=upload_type)
        print(f"[INFO] File/s loaded")
        self.embedding_manager.add_docs_to_vector_store(docs, chunk=False)

        
        
        
        


