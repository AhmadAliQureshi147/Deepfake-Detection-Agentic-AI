/** English UI copy (single-language app). */
export const copy = {
  meta: {
    title: "GUARD · Deepfake Detection",
    subtitle:
      "Check one image or audio recording for signs of manipulation or AI generation.",
  },
  upload: {
    label: "Image or audio",
    hint: "Images: JPG or PNG. Audio: WAV, MP3, FLAC, OGG, Opus, M4A, AAC or WebM (audio only). Maximum 15 MiB and 5 minutes per recording.",
    analyze: "Analyze",
    clear: "Clear",
    busy: "Analyzing…",
    processingTitle: "Processing your image",
    processingSubtitle:
      "Running multiple AI agents on the server — this usually takes about 4–7 minutes on a laptop CPU.",
    processingWhySlow:
      "Time goes to the on-device deepfake model, seven forensic checks, Sightengine (if configured), and the CrewAI supervisor crew. The page stays open until the full report is ready.",
    downloadPdf: "Download PDF report",
    logTitle: "Analysis log",
    logHint: "Live status while the run is in progress.",
    brainLabel: "LLM brain",
    brainNone: "None",
    brainGrok: "Grok",
    brainNoneHint:
      "None is selected. Forensic scores still run. No narrative is sent to a language model.",
    brainGrokHint:
      "Grok writes the supervisor note and the narrative. Derived metrics are sent to the configured model.",
  },
  report: {
    title: "Analysis Report",
    newAnalysis: "New Analysis",
    previous: "Previous",
    next: "Next",
    sectionProgress: "Section",
    of: "of",
    stepSummary: "Detection summary",
    stepAgents: "Evidence modules",
    stepLocalization: "Where the model looked",
    stepExplain: "How to read the results",
  },
  results: {
    title: "Detection",
    tabHint: "Flow: detection (above) → maps → how to read.",
    emptyHint: "Upload an image or a speech recording and choose Analyze. When the run finishes, you will be taken to the full report.",
    fake: "Likely synthetic / AI-generated",
    real: "Likely authentic photograph",
    confidence: "Confidence (predicted class)",
    probFake: "Estimated P(synthetic)",
    probReal: "Estimated P(authentic)",
  },
  tabs: {
    localization: "Localization",
    explain: "Explainability",
    agents: "Evidence modules",
  },
  agentic: {
    title: "Evidence checks",
    crewManagerTitle: "Crew Manager Agent",
    crewManagerSubtitle: "Supervisor — task distribution, coordination, and final decision",
    summaryLabel: "Evidence Fusion Agent",
    riskLabel: "Risk level",
    verdictLabel: "Combined assessment",
    engineLabel: "Pipeline",
    contradictionsTitle: "Conflicting signals",
    humanReviewTitle: "Human review recommended",
    humanReviewBody:
      "Checks did not all agree, or evidence was thin. Use the verdict as a starting point and have a person verify the file.",
    qualityLimitedTitle: "Confidence limited by image quality",
    qualityLimitedBody:
      "This file is small or heavily compressed. Scores are shown for screening but should not be treated as definite proof—use a sharper original if you can.",
    agentStatus: {
      completed: "Completed",
      skipped: "Skipped",
      error: "Error",
    },
    riskLevels: {
      low: "Low",
      medium: "Medium",
      high: "High",
      unknown: "Unknown",
    },
    verdicts: {
      likely_ai_generated: "Likely AI-generated",
      likely_face_manipulated: "Likely face-manipulated deepfake",
      likely_authentic: "Likely authentic",
      needs_human_review: "Needs human review",
    },
    evidenceTitles: {
      local_model: "Local Model Agent",
      sightengine: "Sightengine Agent",
      metadata: "File & camera tags",
      ocr: "OCR Agent",
      image_quality: "Image Quality & Compression Agent",
      noise_sharpness: "Noise and Sharpness Analysis Agent",
    },
    findingsTitle: "Found in this image",
    notFoundInImageTitle: "Not found in this image",
    investigationLogTitle: "Crew audit log",
    noFindings: "No findings reported.",
    durationLabel: "Duration",
    scoreLabel: "Risk score",
    metadataDetailsTitle: "Embedded file details",
  },
  metadata: {
    readingTitle: "What file tags tell you",
    readingIntro:
      "These values come from data stored inside the image file (camera app, phone, or editor). They help with when/where/how the picture was saved. They do not replace the AI photo score. Missing GPS is normal. “File last written” often changes when you download or resave—not always when the photo was taken.",
    readingTimestamps:
      "Best capture time is usually DateTimeOriginal or CreateDate. EXIF ModifyDate means metadata was edited later. File modify date is when the file was last saved on disk.",
    primaryTimeLabel: "Best capture time in the file",
    embeddedGpsLabel: "GPS in file",
    embeddedGpsAbsent:
      "Not in the file — common when location was off or an app removed tags. Not proof of a fake by itself.",
    embeddedGpsPresent: "This file still contains location coordinates in its tags.",
    dateLabels: {
      date_time_original: "Capture time (DateTimeOriginal)",
      create_date: "Create / encode time (CreateDate)",
      modify_date: "EXIF metadata last changed (ModifyDate)",
      file_modify_date: "File last saved on disk (not always shutter time)",
    } as Record<string, string>,
  },
  localization: {
    body:
      "Warm colors show where the on-device AI paid most attention when it chose real vs fake. That is not the same as “where an editor changed pixels.” For “authentic” photos, highlights often land on clothes, hair, or background because those cues drove the score.",
    readingTheMap:
      "The face is not always the brightest area. This model also uses scene texture and compression patterns. That can look odd but matches how the score was calculated.",
    fidelityTitle: "How to read these maps",
    fidelity:
      "Maps show what influenced this AI—they do not by themselves prove copy-paste, face swap, or Photoshop. Use them together with the verdict and the checklist rows below.",
    heatmap: "Heatmap (128×128)",
    overlay: "Heatmap on your photo",
    uploadedImage: "Uploaded image (analyzed)",
    faceOverlay: "Face detection overlay",
    faceSaliency: "Face-region saliency",
    elaMap: "ELA re-compression map",
    noiseMap: "Noise residual map",
    galleryTitle: "Forensic visuals",
    heatmapUnavailable:
      "No heatmap for this run. The verdict and percentages above are still valid.",
  },
  explain: {
    title: "Understanding this run",
    secThisRun: "Scores for this image",
    secSpatial: "Attention map",
    secUncertainty: "Limits of this tool",
  },
  errors: {
    connection:
      "Cannot reach the FastAPI backend. Typical fixes: run npm start from the project root (API :8000, UI :3000). On the same PC use http://127.0.0.1:3000 (not the LAN IP) and set NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 in frontend/.env.local. On your phone use http://<LAN-IP>:3000 and allow Windows firewall ports 3000 and 8000.",
    connectionMidRun:
      "The connection to the API dropped during analysis (often after 1–3 minutes). The API process may have crashed (out of memory) or Windows firewall blocked port 8000. Check the terminal where [api] runs for a Python error. Fixes: use http://127.0.0.1:3000 on the same PC, copy frontend/.env.local.example to frontend/.env.local, restart npm start, and try a smaller image. Set API_RELOAD=0 before npm start if the API keeps restarting.",
    needFile: "Choose an image or audio file first.",
    sessionStoreFailed:
      "Analysis completed on the server, but this browser could not keep the report (private mode, storage blocked, or quota exceeded). Try a normal window, clear site data for this site, or refresh and analyze again — do not open an old results bookmark.",
    previewMismatch:
      "The photo preview does not match this analysis (an older report was still in browser storage). All maps and scores below are for the analyzed file named in the report — ignore the wrong preview thumbnail.",
    reportNotFound:
      "This browser no longer has that report. Go back and run Analyze again on the same file.",
    reportImagesMissing:
      "Scores and agent findings are shown, but forensic map images could not be loaded from browser storage. Run Analyze again if you need the heatmaps and ELA panels.",
    pdfNeedResult: "Run an analysis first, then download the PDF.",
  },
} as const;
