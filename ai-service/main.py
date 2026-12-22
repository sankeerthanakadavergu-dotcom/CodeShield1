
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tree_sitter import Parser
from tree_sitter_language_pack import get_language
from collections import Counter
from pathlib import Path
from uuid import UUID

app = FastAPI(title="CodeShield AI Service")


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class ParseRequest(BaseModel):
    language: str
    code: str


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "CodeShield AI Service is running"
    }


# --------------------------------------------------
# INDIVIDUAL SOURCE CODE PARSING
# --------------------------------------------------

@app.post("/parse")
def parse_code(request: ParseRequest):

    language = request.language.lower()

    if language not in ["java", "python"]:
        raise HTTPException(
            status_code=400,
            detail="Currently supported languages: Java and Python"
        )

    try:
        grammar = get_language(language)
        parser = Parser(grammar)

        source_code = request.code.encode("utf-8")
        tree = parser.parse(source_code)

        root = tree.root_node

        node_counts = Counter()
        declarations = []

        declaration_types = {
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "method_declaration",
            "class_definition",
            "function_definition"
        }

        def traverse(node):

            node_counts[node.type] += 1

            if node.type in declaration_types:
                declarations.append({
                    "type": node.type,
                    "start_line": node.start_point.row + 1,
                    "end_line": node.end_point.row + 1
                })

            for child in node.children:
                traverse(child)

        traverse(root)

        return {
            "language": language,
            "parsing_successful": not root.has_error,
            "syntax_errors_detected": root.has_error,
            "total_nodes": sum(node_counts.values()),
            "node_types": dict(node_counts),
            "declarations": declarations
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# UPLOADED PROJECT STORAGE LOCATION
# --------------------------------------------------

UPLOAD_ROOT = (
    Path(__file__).resolve().parent.parent
    / "backend"
    / "uploads"
).resolve()


# --------------------------------------------------
# COUNT ALL AST NODES
# --------------------------------------------------

def count_nodes(node):

    return 1 + sum(
        count_nodes(child)
        for child in node.children
    )


# --------------------------------------------------
# AUTOMATIC PROJECT FILE PARSING
# --------------------------------------------------

@app.get("/parse-project/{project_id}")
def parse_project(project_id: str):

    # Validate project ID
    try:
        project_uuid = UUID(project_id)

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid project ID"
        )

    # Locate uploaded project
    project_path = (
        UPLOAD_ROOT / str(project_uuid)
    ).resolve()

    if not project_path.is_relative_to(UPLOAD_ROOT):
        raise HTTPException(
            status_code=400,
            detail="Invalid project path"
        )

    if not project_path.is_dir():
        raise HTTPException(
            status_code=404,
            detail="Uploaded project not found"
        )

    results = []

    # Supported source file extensions
    language_map = {
        ".java": "java",
        ".py": "python"
    }

    # Process uploaded files
    for file_path in project_path.rglob("*"):

        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        language = language_map.get(extension)

        # Skip unsupported languages
        if language is None:
            continue

        try:
            # Read source code
            code = file_path.read_text(
                encoding="utf-8"
            )

            # Create parser
            parser = Parser(
                get_language(language)
            )

            # Generate AST
            tree = parser.parse(
                code.encode("utf-8")
            )

            root = tree.root_node

            declarations = []

            declaration_types = {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "method_declaration",
                "class_definition",
                "function_definition"
            }

            # Extract class and function declarations
            def traverse(node):

                if node.type in declaration_types:

                    declarations.append({
                        "type": node.type,
                        "start_line": node.start_point.row + 1,
                        "end_line": node.end_point.row + 1
                    })

                for child in node.children:
                    traverse(child)

            traverse(root)

            # Store parsing result
            results.append({

                "file": str(
                    file_path.relative_to(project_path)
                ),

                "language": language,

                "parsing_successful": not root.has_error,

                "syntax_errors_detected": root.has_error,

                "total_nodes": count_nodes(root),

                "declarations": declarations

            })

        except Exception as error:

            results.append({

                "file": str(
                    file_path.relative_to(project_path)
                ),

                "error": str(error)

            })

    # Return project parsing report
    return {

        "project_id": str(project_uuid),

        "parsed_files": len(results),

        "results": results

    }
