
import { useRef, useState } from "react";
import "./App.css";

const API_URL = "http://localhost:8080";
const AI_URL = "http://127.0.0.1:8000";

function App() {
  const fileInput = useRef(null);

  const [projectName, setProjectName] = useState("");
  const [files, setFiles] = useState([]);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState("");
  const [uploadResult, setUploadResult] = useState(null);
  const [parseResult, setParseResult] = useState(null);
  const [activePage, setActivePage] = useState("Overview");

  const supportedExtensions = [
    ".java", ".py", ".c", ".h", ".cpp", ".hpp",
    ".cc", ".js", ".jsx", ".ts", ".tsx",
    ".html", ".css", ".zip"
  ];

  const handleFiles = (selectedFiles) => {
    const selected = Array.from(selectedFiles);

    if (!selected.length) return;

    setFiles((previous) => [...previous, ...selected]);
    setUploadResult(null);
    setParseResult(null);
    setMessage("");
  };

  const removeFile = (index) => {
    setFiles((previous) =>
      previous.filter((_, i) => i !== index)
    );
  };

  const handleUpload = async () => {
    if (!projectName.trim()) {
      setMessage("Please enter a project name.");
      return;
    }

    if (!files.length) {
      setMessage("Please select at least one source file or ZIP.");
      return;
    }

    setUploading(true);
    setMessage("");
    setUploadResult(null);
    setParseResult(null);

    try {
      const formData = new FormData();
      formData.append("projectName", projectName);

      files.forEach((file) => {
        formData.append("files", file);
      });

      const uploadResponse = await fetch(
        `${API_URL}/api/projects/upload`,
        {
          method: "POST",
          body: formData
        }
      );

      if (!uploadResponse.ok) {
        throw new Error("Project upload failed. Check the backend.");
      }

      const uploadData = await uploadResponse.json();

      setUploadResult(uploadData);
      setMessage("Project uploaded successfully.");

      // Automatically parse supported uploaded files
      if (uploadData.projectId) {
        try {
          const parseResponse = await fetch(
            `${AI_URL}/parse-project/${uploadData.projectId}`
          );

          if (!parseResponse.ok) {
            throw new Error("Parsing request failed.");
          }

          const parseData = await parseResponse.json();
          setParseResult(parseData);
        } catch (error) {
          setMessage(
            "Upload successful, but parsing failed. Check whether FastAPI is running."
          );
        }
      }

    } catch (error) {
      setMessage(error.message || "Something went wrong.");
    } finally {
      setUploading(false);
    }
  };

  const languageCounts = uploadResult?.languageCounts || {};

  const totalDetectedLanguages = Object.keys(languageCounts).length;

  return (
    <div className="app-shell">

      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">C</div>
          <div>
            <h2>CodeShield</h2>
            <span>AI CODE SECURITY</span>
          </div>
        </div>

        <div className="nav-heading">WORKSPACE</div>

        <nav>
          {[
            ["Overview", "◫"],
            ["Projects", "▣"],
            ["Code Analysis", "⌘"],
            ["Reports", "▤"]
          ].map(([name, icon]) => (
            <button
              key={name}
              className={`nav-item ${activePage === name ? "active" : ""}`}
              onClick={() => setActivePage(name)}
            >
              <span>{icon}</span>
              {name}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="service-status">
            <span className="status-dot"></span>
            <div>
              <strong>Development Mode</strong>
              <small>Local environment</small>
            </div>
          </div>
          <p>CodeShield v1.0</p>
        </div>
      </aside>

      <main className="main-content">

        <header className="topbar">
          <div>
            <span className="breadcrumb">Workspace / </span>
            <strong>{activePage}</strong>
          </div>
          <div className="topbar-right">
            <span className="environment-label">LOCAL ENVIRONMENT</span>
            <div className="profile-icon">CS</div>
          </div>
        </header>

        <section className="page-content">

          <div className="welcome-section">
            <div>
              <span className="eyebrow">CODE SECURITY PLATFORM</span>
              <h1>Security Analysis Workspace</h1>
              <p>
                Upload, inspect and analyze your source code with
                AI-powered security analysis.
              </p>
            </div>
            <div className="shield-art">⬡</div>
          </div>

          <section className="stats-grid">
            <div className="stat-card">
              <span className="stat-label">PROJECT STATUS</span>
              <h2>{uploadResult ? "Uploaded" : "Ready"}</h2>
              <span className="stat-description">
                {uploadResult ? "Project stored successfully" : "Waiting for project"}
              </span>
            </div>

            <div className="stat-card">
              <span className="stat-label">TOTAL FILES</span>
              <h2>{uploadResult?.totalFiles ?? files.length}</h2>
              <span className="stat-description">Project source files</span>
            </div>

            <div className="stat-card">
              <span className="stat-label">LANGUAGES DETECTED</span>
              <h2>{uploadResult ? totalDetectedLanguages : "—"}</h2>
              <span className="stat-description">Based on file extensions</span>
            </div>

            <div className="stat-card">
              <span className="stat-label">FILES PARSED</span>
              <h2>{parseResult?.parsed_files ?? "—"}</h2>
              <span className="stat-description">Java and Python currently</span>
            </div>
          </section>

          <div className="section-heading">
            <div>
              <h2>Upload Project</h2>
              <p>Start a new source code security analysis.</p>
            </div>
            <span className="step-label">STEP 01 · SOURCE INPUT</span>
          </div>

          <section className="upload-card">
            <label className="field-label" htmlFor="projectName">
              PROJECT NAME
            </label>

            <input
              id="projectName"
              className="project-input"
              type="text"
              placeholder="Enter your project name"
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
            />

            <div
              className={`drop-zone ${dragging ? "dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                handleFiles(e.dataTransfer.files);
              }}
            >
              <div className="upload-icon">↑</div>
              <h3>Drag and drop your source files here</h3>
              <p>Upload individual files or a complete ZIP project</p>

              <button
                className="browse-button"
                onClick={() => fileInput.current.click()}
              >
                Browse Files
              </button>

              <input
                ref={fileInput}
                type="file"
                multiple
                accept=".java,.py,.c,.h,.cpp,.hpp,.cc,.js,.jsx,.ts,.tsx,.html,.css,.zip"
                hidden
                onChange={(e) => {
                  handleFiles(e.target.files);
                  e.target.value = "";
                }}
              />

              <span className="file-hint">
                Maximum individual file size: 25 MB
              </span>
            </div>

            <div className="supported-section">
              <span className="field-label">SUPPORTED FILE TYPES</span>
              <div className="language-tags">
                {["Java", "Python", "C", "C++", "JavaScript", "TypeScript", "HTML", "CSS", "ZIP"].map((language) => (
                  <span key={language}>{language}</span>
                ))}
              </div>
              <p className="support-note">
                Language detection is available for these extensions.
                Java and Python AST parsing is currently implemented.
              </p>
            </div>

            {files.length > 0 && (
              <div className="selected-files">
                <div className="selected-heading">
                  <strong>Selected Files ({files.length})</strong>
                  <button onClick={() => setFiles([])}>Clear all</button>
                </div>

                {files.map((file, index) => (
                  <div className="file-row" key={`${file.name}-${index}`}>
                    <span className="file-symbol">▤</span>
                    <span className="file-name">{file.name}</span>
                    <span className="file-size">
                      {(file.size / 1024).toFixed(1)} KB
                    </span>
                    <button onClick={() => removeFile(index)}>×</button>
                  </div>
                ))}
              </div>
            )}

            {message && (
              <div className={`message ${uploadResult ? "success-message" : "error-message"}`}>
                {message}
              </div>
            )}

            <button
              className="analyze-button"
              onClick={handleUpload}
              disabled={uploading}
            >
              {uploading ? "Uploading and Parsing..." : "Upload & Analyze Project"}
              <span>→</span>
            </button>
          </section>

          {uploadResult && (
            <section className="results-section">
              <div className="section-heading">
                <div>
                  <h2>Project Information</h2>
                  <p>Upload and storage details</p>
                </div>
                <span className="success-pill">UPLOAD SUCCESSFUL</span>
              </div>

              <div className="result-card">
                <div className="result-row">
                  <span>Project Name</span>
                  <strong>{uploadResult.projectName}</strong>
                </div>
                <div className="result-row">
                  <span>Project ID</span>
                  <code>{uploadResult.projectId}</code>
                </div>
                <div className="result-row">
                  <span>Storage Status</span>
                  <strong>{uploadResult.storageStatus || "Stored locally"}</strong>
                </div>
                <div className="result-row">
                  <span>Total Files</span>
                  <strong>{uploadResult.totalFiles}</strong>
                </div>
              </div>

              <div className="section-heading compact-heading">
                <div>
                  <h2>Language Detection</h2>
                  <p>Languages identified from uploaded file extensions</p>
                </div>
              </div>

              <div className="language-results">
                {Object.entries(languageCounts).map(([language, count]) => (
                  <div className="language-result" key={language}>
                    <span>{language}</span>
                    <strong>{count} file(s)</strong>
                  </div>
                ))}
              </div>

              {uploadResult.unsupportedFiles?.length > 0 && (
                <div className="warning-panel">
                  <strong>Unsupported files</strong>
                  <p>{uploadResult.unsupportedFiles.join(", ")}</p>
                </div>
              )}
            </section>
          )}

          {parseResult && (
            <section className="results-section">
              <div className="section-heading">
                <div>
                  <h2>Source Parsing Results</h2>
                  <p>Tree-sitter Abstract Syntax Tree analysis</p>
                </div>
                <span className="success-pill">PARSING COMPLETED</span>
              </div>

              <div className="parse-summary">
                <div>
                  <span>Parsed Files</span>
                  <strong>{parseResult.parsed_files}</strong>
                </div>
                <div>
                  <span>Successful Files</span>
                  <strong>
                    {parseResult.results.filter((r) => r.parsing_successful).length}
                  </strong>
                </div>
                <div>
                  <span>Syntax Errors</span>
                  <strong>
                    {parseResult.results.filter((r) => r.syntax_errors_detected).length}
                  </strong>
                </div>
              </div>

              {parseResult.results.map((result, index) => (
                <div className="parse-file-card" key={`${result.file}-${index}`}>
                  <div className="parse-file-heading">
                    <div>
                      <strong>{result.file}</strong>
                      <span>{result.language?.toUpperCase()}</span>
                    </div>
                    <span className={result.parsing_successful ? "parsed-status" : "failed-status"}>
                      {result.parsing_successful ? "Parsed successfully" : "Parsing failed"}
                    </span>
                  </div>

                  {result.error ? (
                    <p className="parse-error">{result.error}</p>
                  ) : (
                    <>
                      <div className="node-count">
                        <strong>{result.total_nodes}</strong>
                        <span>AST Nodes</span>
                      </div>

                      <div className="declaration-list">
                        <strong>Detected Declarations</strong>
                        {result.declarations.map((item, i) => (
                          <div className="declaration-row" key={i}>
                            <span>{item.type}</span>
                            <span>Lines {item.start_line}–{item.end_line}</span>
                          </div>
                        ))}
                        {result.declarations.length === 0 && (
                          <p>No class or function declarations found.</p>
                        )}
                      </div>
                    </>
                  )}
                </div>
              ))}
            </section>
          )}

          <footer className="footer">
            CodeShield · AI-Powered Source Code Security Analysis
            <span>Development Version 1.0</span>
          </footer>

        </section>
      </main>
    </div>
  );
}

export default App;
