
package com.codeshield.backend.controller;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

@RestController
@RequestMapping("/api/projects")
@CrossOrigin(origins = "http://localhost:5173")
public class ProjectUploadController {

    private static final Path UPLOAD_ROOT =
            Paths.get("uploads").toAbsolutePath().normalize();

    private static final int MAX_ENTRIES = 1000;

    private static final long MAX_ENTRY_SIZE =
            10L * 1024 * 1024;

    private static final long MAX_TOTAL_SIZE =
            100L * 1024 * 1024;

    private static final long MAX_SINGLE_FILE_SIZE =
            25L * 1024 * 1024;


    // MAIN UPLOAD API
    @PostMapping("/upload")
    public ResponseEntity<?> uploadProject(

            @RequestParam("projectName") String projectName,

            @RequestParam("files") List<MultipartFile> files) {

        if (projectName == null || projectName.isBlank()) {

            return ResponseEntity.badRequest()
                    .body(Map.of(
                            "error", "Project name is required"
                    ));
        }

        if (files == null || files.isEmpty()) {

            return ResponseEntity.badRequest()
                    .body(Map.of(
                            "error", "Please upload files"
                    ));
        }

        String projectId = UUID.randomUUID().toString();

        Path projectDirectory =
                UPLOAD_ROOT.resolve(projectId).normalize();

        Map<String, Integer> languageCounts =
                new LinkedHashMap<>();

        List<String> unsupportedFiles =
                new ArrayList<>();

        int totalFiles = 0;

        try {

            Files.createDirectories(projectDirectory);

            for (MultipartFile file : files) {

                String filename = file.getOriginalFilename();

                if (filename == null || filename.isBlank()) {

                    throw new IllegalArgumentException(
                            "Invalid filename"
                    );
                }

                if (file.isEmpty()) {

                    throw new IllegalArgumentException(
                            "Empty file: " + filename
                    );
                }

                // ZIP FILE PROCESSING
                if (filename.toLowerCase(Locale.ROOT)
                        .endsWith(".zip")) {

                    int zipFiles = processZip(
                            file,
                            projectDirectory,
                            languageCounts,
                            unsupportedFiles
                    );

                    totalFiles += zipFiles;

                }

                // INDIVIDUAL FILE PROCESSING
                else {

                    String safeName = Paths.get(
                            filename.replace('\\', '/')
                    ).getFileName().toString();

                    if (safeName.isBlank()) {
                        throw new IllegalArgumentException(
                                "Invalid filename"
                        );
                    }

                    Path target = projectDirectory
                            .resolve(safeName)
                            .normalize();

                    if (!target.startsWith(projectDirectory)) {

                        throw new IllegalArgumentException(
                                "Invalid file path"
                        );
                    }

                    try (InputStream input =
                                 file.getInputStream()) {

                        saveLimited(
                                input,
                                target,
                                MAX_SINGLE_FILE_SIZE
                        );
                    }

                    totalFiles++;

                    addFile(
                            safeName,
                            languageCounts,
                            unsupportedFiles
                    );
                }
            }

            // SUCCESS RESPONSE
            Map<String, Object> response =
                    new LinkedHashMap<>();

            response.put("projectName", projectName);
            response.put("projectId", projectId);
            response.put("totalFiles", totalFiles);
            response.put("languageCounts", languageCounts);
            response.put("unsupportedFiles", unsupportedFiles);

            response.put(
                    "storagePath",
                    projectDirectory.toString()
            );

            response.put(
                    "storageStatus",
                    "Files saved successfully"
            );

            response.put(
                    "status",
                    "Upload processed successfully"
            );

            return ResponseEntity.ok(response);

        } catch (IOException | IllegalArgumentException e) {

            deleteDirectory(projectDirectory);

            return ResponseEntity.badRequest()
                    .body(Map.of(
                            "error",
                            e.getMessage() != null
                                    ? e.getMessage()
                                    : "Upload failed"
                    ));
        }
    }


    // PROCESS ZIP FILE
    private int processZip(

            MultipartFile file,

            Path projectDirectory,

            Map<String, Integer> languageCounts,

            List<String> unsupportedFiles

    ) throws IOException {

        int fileCount = 0;

        int entryCount = 0;

        long totalSize = 0;

        try (ZipInputStream zip =
                     new ZipInputStream(file.getInputStream())) {

            ZipEntry entry;

            while ((entry = zip.getNextEntry()) != null) {

                entryCount++;

                if (entryCount > MAX_ENTRIES) {

                    throw new IllegalArgumentException(
                            "ZIP contains too many entries"
                    );
                }

                String entryName = entry.getName()
                        .replace('\\', '/');

                Path target = validatePath(
                        entryName,
                        projectDirectory
                );

                if (entry.isDirectory()) {

                    Files.createDirectories(target);

                    zip.closeEntry();

                    continue;
                }

                long remainingSize =
                        MAX_TOTAL_SIZE - totalSize;

                long allowedSize = Math.min(
                        MAX_ENTRY_SIZE,
                        remainingSize
                );

                if (allowedSize <= 0) {

                    throw new IllegalArgumentException(
                            "ZIP contents exceed 100 MB"
                    );
                }

                // IMPORTANT:
                // saveLimited does not close the ZIP stream.
                // The next ZIP entry can therefore be read.

                long entrySize = saveLimited(
                        zip,
                        target,
                        allowedSize
                );

                totalSize += entrySize;

                fileCount++;

                addFile(
                        entryName,
                        languageCounts,
                        unsupportedFiles
                );

                zip.closeEntry();
            }
        }

        return fileCount;
    }


    // VALIDATE ZIP PATHS
    private Path validatePath(

            String name,

            Path projectDirectory

    ) {

        if (name == null || name.isBlank()
                || name.startsWith("/")
                || name.contains(":")) {

            throw new IllegalArgumentException(
                    "Invalid ZIP entry path"
            );
        }

        Path target = projectDirectory
                .resolve(name)
                .normalize();

        if (!target.startsWith(projectDirectory)
                || target.equals(projectDirectory)) {

            throw new IllegalArgumentException(
                    "Unsafe ZIP entry path detected"
            );
        }

        return target;
    }


    // SAVE FILE WITH SIZE LIMIT
    private long saveLimited(

            InputStream input,

            Path target,

            long maxSize

    ) throws IOException {

        Files.createDirectories(target.getParent());

        if (Files.exists(target)) {

            throw new IllegalArgumentException(
                    "Duplicate file path: "
                            + target.getFileName()
            );
        }

        long count = 0;

        byte[] buffer = new byte[8192];

        // Do not close the input stream here.
        // ZIP processing must continue using the same stream.

        try (OutputStream output =
                     Files.newOutputStream(
                             target,
                             StandardOpenOption.CREATE_NEW
                     )) {

            int bytesRead;

            while ((bytesRead = input.read(buffer)) != -1) {

                count += bytesRead;

                if (count > maxSize) {

                    throw new IllegalArgumentException(
                            "File exceeds permitted size"
                    );
                }

                output.write(buffer, 0, bytesRead);
            }
        }

        return count;
    }


    // DETECT PROGRAMMING LANGUAGE
    private void addFile(

            String filename,

            Map<String, Integer> languageCounts,

            List<String> unsupportedFiles

    ) {

        String lowerName =
                filename.toLowerCase(Locale.ROOT);

        String language = detectLanguage(lowerName);

        if (language.equals("Unsupported")) {

            unsupportedFiles.add(filename);

        } else {

            languageCounts.merge(
                    language,
                    1,
                    Integer::sum
            );
        }
    }


    private String detectLanguage(String filename) {

        if (filename.endsWith(".java"))
            return "Java";

        if (filename.endsWith(".py"))
            return "Python";

        if (filename.endsWith(".c")
                || filename.endsWith(".h"))
            return "C";

        if (filename.endsWith(".cpp")
                || filename.endsWith(".hpp")
                || filename.endsWith(".cc"))
            return "C++";

        if (filename.endsWith(".js")
                || filename.endsWith(".jsx"))
            return "JavaScript";

        if (filename.endsWith(".ts")
                || filename.endsWith(".tsx"))
            return "TypeScript";

        if (filename.endsWith(".html"))
            return "HTML";

        if (filename.endsWith(".css"))
            return "CSS";

        return "Unsupported";
    }


    // DELETE PROJECT FILES IF UPLOAD FAILS
    private void deleteDirectory(Path directory) {

        if (!Files.exists(directory)) {
            return;
        }

        try (var paths = Files.walk(directory)) {

            paths.sorted(Comparator.reverseOrder())
                    .forEach(path -> {

                        try {

                            Files.deleteIfExists(path);

                        } catch (IOException ignored) {
                            // Best-effort cleanup
                        }
                    });

        } catch (IOException ignored) {
            // Best-effort cleanup
        }
    }
}
