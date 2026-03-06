"""
DeepFake Anti-Forensics Streamlit Demo App
============================================
A hackathon MVP for detecting anti-forensic techniques in images.

This app demonstrates rule-based detection of:
- Metadata Stripping
- Compression Artifacts  
- Resizing/Resampling
- Noise Smoothing/Blurring

Author: Digital Forensics Demo
"""

import os
import hashlib
import uuid
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple, List

import streamlit as st
import numpy as np
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.units import inch


# ============================================================================
# CONFIGURATION
# ============================================================================

UPLOAD_DIR = Path("app/uploads")
REPORT_DIR = Path("app/reports")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Technique weights for correlation
TECHNIQUE_WEIGHTS = {
    "Metadata Stripping": 0.20,
    "Compression Artifacts": 0.25,
    "Resizing/Resampling": 0.25,
    "Noise Smoothing/Blurring": 0.30
}


# ============================================================================
# HELPER FUNCTIONS - HASHING & METADATA
# ============================================================================

def compute_sha256(file_path: str) -> str:
    """Compute SHA-256 forensic hash of file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def extract_metadata(file_path: str) -> Dict[str, Any]:
    """Extract EXIF metadata from image."""
    metadata = {
        "has_exif": False,
        "exif_data": {},
        "image_info": {}
    }
    
    try:
        with Image.open(file_path) as img:
            metadata["image_info"] = {
                "format": img.format,
                "mode": img.mode,
                "size": img.size,
                "width": img.width,
                "height": img.height
            }
            
            exif_data = img.getexif()
            if exif_data is not None:
                metadata["has_exif"] = True
                from PIL.ExifTags import TAGS
                for tag_id, value in exif_data.items():
                    tag = TAGS.get(tag_id, tag_id)
                    metadata["exif_data"][str(tag)] = str(value)[:100]
    except Exception as e:
        pass
    
    return metadata


# ============================================================================
# ANTI-FORENSIC DETECTORS (RULE-BASED)
# ============================================================================

def detect_metadata_stripping(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Detect if metadata has been stripped from image.
    
    Forensic Logic:
    - Professional cameras preserve EXIF data
    - Complete stripping indicates intentional removal
    - Missing critical tags (Make, Model, DateTime) is suspicious
    """
    result = {
        "technique": "Metadata Stripping",
        "detected": False,
        "confidence": 0.0,
        "explanation": "",
        "evidence": []
    }
    
    has_exif = metadata.get("has_exif", False)
    exif_data = metadata.get("exif_data", {})
    img_format = metadata.get("image_info", {}).get("format")
    
    if not has_exif:
        result["detected"] = True
        result["confidence"] = 0.85
        result["explanation"] = (
            "No EXIF metadata found. Professional cameras and editing software "
            "typically preserve some metadata. Complete removal is a common "
            "anti-forensic technique to hide image origin."
        )
        result["evidence"].append("No EXIF data present in image")
    
    # Check for missing critical tags in JPEG
    critical_tags = ["Make", "Model", "DateTime", "Software", "Orientation"]
    missing = [t for t in critical_tags if t not in exif_data]
    
    if img_format == "JPEG" and len(missing) >= 3:
        result["detected"] = True
        result["confidence"] = max(result["confidence"], 0.65)
        result["explanation"] = result["explanation"] or (
            "Multiple critical EXIF tags missing. This may indicate "
            "intentional metadata removal."
        )
        result["evidence"].append(f"Missing tags: {', '.join(missing)}")
    
    return result


def detect_compression_artifacts(file_path: str) -> Dict[str, Any]:
    """
    Detect JPEG compression artifacts indicating recompression.
    
    Forensic Logic:
    - JPEG compression uses 8x8 blocks
    - Double compression creates characteristic patterns
    - Quality degradation leaves detectable signatures
    """
    result = {
        "technique": "Compression Artifacts",
        "detected": False,
        "confidence": 0.0,
        "explanation": "",
        "evidence": []
    }
    
    try:
        with Image.open(file_path) as img:
            img_array = np.array(img.convert('RGB'))
            gray = np.mean(img_array, axis=2)
            
            # Detect blocking artifacts (8x8 block boundaries)
            h, w = gray.shape
            h = (h // 8) * 8
            w = (w // 8) * 8
            gray = gray[:h, :w]
            
            block_variances = []
            for i in range(0, h, 8):
                for j in range(0, w, 8):
                    block = gray[i:i+8, j:j+8]
                    block_variances.append(np.var(block))
            
            if len(block_variances) > 4:
                # Check for periodic patterns in variance
                variance_diff = np.diff(block_variances)
                variance_diff = variance_diff[variance_diff != 0]
                
                if len(variance_diff) > 0:
                    score = np.std(variance_diff)
                    
                    if score > 15:  # Blocking artifact threshold
                        result["detected"] = True
                        result["confidence"] = min(0.85, max(0.4, score / 30))
                        result["explanation"] = (
                            "JPEG blocking artifacts detected. The 8x8 block structure "
                            "of JPEG compression shows abnormal patterns, suggesting "
                            "multiple compression cycles (recompression)."
                        )
                        result["evidence"].append(f"Blocking artifact score: {score:.2f}")
            
            # Estimate quality from high-frequency content
            fft = np.fft.fft2(gray)
            magnitude = np.abs(np.fft.fftshift(fft))
            
            center_h, center_w = h // 2, w // 2
            high_freq = magnitude[center_h-20:center_h+20, :].mean() + \
                       magnitude[:, center_w-20:center_w+20].mean()
            low_freq = magnitude.mean()
            
            freq_ratio = high_freq / (low_freq + 1e-10)
            
            if freq_ratio < 0.15:  # Low quality indicator
                result["detected"] = result["detected"] or True
                result["confidence"] = max(result["confidence"], 0.55)
                result["evidence"].append(f"Low frequency content ratio: {freq_ratio:.3f}")
                
                if not result["explanation"]:
                    result["explanation"] = (
                        "Image shows signs of low quality or multiple compressions. "
                        "High-frequency detail loss is consistent with recompression."
                    )
    
    except Exception as e:
        result["evidence"].append(f"Analysis error: {str(e)}")
    
    return result


def detect_resizing(file_path: str) -> Dict[str, Any]:
    """
    Detect resizing/resampling operations.
    
    Forensic Logic:
    - Resizing uses interpolation (Lanczos, bicubic, bilinear)
    - Creates specific artifacts in frequency domain
    - Upscaling leaves detectable patterns
    """
    result = {
        "technique": "Resizing/Resampling",
        "detected": False,
        "confidence": 0.0,
        "explanation": "",
        "evidence": []
    }
    
    try:
        with Image.open(file_path) as img:
            img_array = np.array(img.convert('RGB'))
            gray = np.mean(img_array, axis=2).astype(np.float32)
            
            # FFT analysis for resizing detection
            h, w = gray.shape
            fft = np.fft.fft2(gray)
            magnitude = np.abs(np.fft.fftshift(fft))
            
            # Check for periodic patterns from resizing
            center_h, center_w = h // 2, w // 2
            
            ring_sum = 0
            ring_count = 0
            for r in range(max(10, h//16), min(h//4, 80)):
                for theta in np.linspace(0, 2*np.pi, 24):
                    y = int(center_h + r * np.sin(theta))
                    x = int(center_w + r * np.cos(theta))
                    if 0 <= y < h and 0 <= x < w:
                        ring_sum += magnitude[y, x]
                        ring_count += 1
            
            avg_ring = ring_sum / (ring_count + 1e-10)
            center_val = magnitude[center_h, center_w]
            
            ratio = center_val / (avg_ring + 1e-10)
            
            if ratio > 40:
                result["detected"] = True
                result["confidence"] = min(0.80, max(0.35, (ratio - 25) / 50))
                result["explanation"] = (
                    "Resizing/resampling indicators detected. The frequency domain "
                    "shows patterns consistent with interpolation-based resizing. "
                    "Deepfake pipelines often resize source images, leaving these traces."
                )
                result["evidence"].append(f"FFT pattern ratio: {ratio:.1f}")
            
            # Edge analysis for interpolation artifacts
            edges_x = np.abs(np.diff(gray, axis=1))
            edges_y = np.abs(np.diff(gray, axis=0))
            
            edge_std_x = np.std(edges_x)
            edge_std_y = np.std(edges_y)
            
            # Unusual edge characteristics may indicate resizing
            if result["detected"] and (edge_std_x < 5 or edge_std_y < 5):
                result["evidence"].append(f"Low edge variance: x={edge_std_x:.2f}, y={edge_std_y:.2f}")
    
    except Exception as e:
        result["evidence"].append(f"Analysis error: {str(e)}")
    
    return result


def detect_noise_smoothing(file_path: str) -> Dict[str, Any]:
    """
    Detect noise smoothing/blurring operations.
    
    Forensic Logic:
    - Natural images have consistent sensor noise
    - Smoothing/blurring distorts noise patterns
    - CFA (Color Filter Array) patterns become inconsistent
    """
    result = {
        "technique": "Noise Smoothing/Blurring",
        "detected": False,
        "confidence": 0.0,
        "explanation": "",
        "evidence": []
    }
    
    try:
        with Image.open(file_path) as img:
            img_array = np.array(img.convert('RGB'))
            gray = np.mean(img_array, axis=2)
            
            # Laplacian variance for blur detection
            # Low variance = blurred
            laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
            
            h, w = gray.shape
            laplacian_result = np.zeros_like(gray)
            
            for i in range(1, h-1):
                for j in range(1, w-1):
                    laplacian_result[i, j] = np.sum(
                        gray[i-1:i+2, j-1:j+2].astype(float) * laplacian
                    )
            
            laplacian_var = np.var(laplacian_result)
            
            if laplacian_var < 100:
                result["detected"] = True
                result["confidence"] = min(0.85, max(0.35, (100 - laplacian_var) / 120))
                result["explanation"] = (
                    "Blur/smoothing detected. The Laplacian variance is low, "
                    "indicating the image has been smoothed or blurred. "
                    "This is often done to reduce deepfake artifacts."
                )
                result["evidence"].append(f"Laplacian variance: {laplacian_var:.2f}")
            
            # Local variance analysis
            block_size = 32
            variances = []
            
            for i in range(0, h - block_size, block_size):
                for j in range(0, w - block_size, block_size):
                    block = gray[i:i+block_size, j:j+block_size]
                    variances.append(np.var(block))
            
            if variances:
                mean_var = np.mean(variances)
                
                if mean_var < 50 and not result["detected"]:
                    result["detected"] = True
                    result["confidence"] = min(0.75, max(0.30, (50 - mean_var) / 60))
                    result["explanation"] = result["explanation"] or (
                        "Abnormally low local variance detected. This suggests "
                        "smoothing operations that remove natural image noise."
                    )
                    result["evidence"].append(f"Mean block variance: {mean_var:.2f}")
                elif mean_var < 50:
                    result["evidence"].append(f"Mean block variance: {mean_var:.2f}")
    
    except Exception as e:
        result["evidence"].append(f"Analysis error: {str(e)}")
    
    return result


# ============================================================================
# CORRELATION ENGINE
# ============================================================================

def compute_correlation(findings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Weighted rule-based correlation of all findings.
    
    Combines individual detector scores into final assessment.
    """
    result = {
        "authenticity_score": 100.0,
        "anti_forensic_likelihood": "Low",
        "detection_count": 0,
        "technique_scores": {}
    }
    
    if not findings:
        return result
    
    total_weight = 0.0
    weighted_sum = 0.0
    
    for finding in findings:
        technique = finding.get("technique", "Unknown")
        detected = finding.get("detected", False)
        confidence = finding.get("confidence", 0.0)
        
        weight = TECHNIQUE_WEIGHTS.get(technique, 0.15)
        
        result["technique_scores"][technique] = {
            "detected": detected,
            "confidence": confidence,
            "weight": weight
        }
        
        if detected:
            result["detection_count"] += 1
            weighted_sum += confidence * weight
            total_weight += weight
    
    if total_weight > 0:
        result["weighted_score"] = weighted_sum / total_weight
    
    result["authenticity_score"] = max(0, 100 - (result.get("weighted_score", 0) * 100))
    
    score = result.get("weighted_score", 0)
    if score >= 0.6:
        result["anti_forensic_likelihood"] = "High"
    elif score >= 0.3:
        result["anti_forensic_likelihood"] = "Medium"
    else:
        result["anti_forensic_likelihood"] = "Low"
    
    return result


# ============================================================================
# PDF REPORT GENERATOR
# ============================================================================

def generate_pdf_report(
    file_path: str,
    file_hash: str,
    file_info: Dict,
    metadata: Dict,
    findings: List[Dict],
    correlation: Dict,
    output_path: str
) -> str:
    """Generate forensic PDF report."""
    
    doc = SimpleDocTemplate(output_path, pagesize=letter, topMargin=0.5*inch)
    styles = getSampleStyleSheet()
    
    story = []
    
    # Title
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=18, alignment=1)
    story.append(Paragraph("DEEPFAKE ANTI-FORENSIC ANALYSIS REPORT", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Spacer(1, 20))
    
    # File Info
    story.append(Paragraph("1. FILE INFORMATION", styles['Heading2']))
    file_data = [
        ["Field", "Value"],
        ["File Name", os.path.basename(file_path)],
        ["SHA-256 Hash", file_hash],
        ["File Size", f"{file_info.get('size_bytes', 0):,} bytes"],
        ["Dimensions", f"{file_info.get('width', 'N/A')} x {file_info.get('height', 'N/A')}"],
        ["Format", file_info.get('format', 'Unknown')]
    ]
    file_table = Table(file_data, colWidths=[2*inch, 4*inch])
    file_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
    ]))
    story.append(file_table)
    story.append(Spacer(1, 20))
    
    # Metadata
    story.append(Paragraph("2. METADATA ANALYSIS", styles['Heading2']))
    if metadata.get("has_exif"):
        story.append(Paragraph("EXIF data found.", styles['Normal']))
    else:
        story.append(Paragraph("No EXIF data detected.", styles['Normal']))
    story.append(Spacer(1, 15))
    
    # Findings
    story.append(Paragraph("3. ANTI-FORENSIC FINDINGS", styles['Heading2']))
    
    for i, finding in enumerate(findings, 1):
        status = "DETECTED" if finding.get("detected") else "NOT DETECTED"
        color = colors.red if finding.get("detected") else colors.green
        
        story.append(Paragraph(f"<b>{i}. {finding.get('technique')}</b>", styles['Normal']))
        story.append(Paragraph(f"Status: <font color='{color.hexval()}'><b>{status}</b></font>", styles['Normal']))
        
        if finding.get("detected"):
            story.append(Paragraph(f"Confidence: {finding.get('confidence', 0)*100:.1f}%", styles['Normal']))
            if finding.get("evidence"):
                for ev in finding["evidence"]:
                    story.append(Paragraph(f"  - {ev}", styles['Normal']))
        story.append(Spacer(1, 10))
    
    # Correlation
    story.append(Paragraph("4. CORRELATION ANALYSIS", styles['Heading2']))
    score_data = [
        ["Metric", "Value"],
        ["Authenticity Score", f"{correlation.get('authenticity_score', 0):.1f}/100"],
        ["Anti-Forensic Likelihood", correlation.get('anti_forensic_likelihood', 'Unknown')],
        ["Techniques Detected", f"{correlation.get('detection_count', 0)}/{len(findings)}"]
    ]
    score_table = Table(score_data, colWidths=[2.5*inch, 3.5*inch])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
    ]))
    story.append(score_table)
    story.append(Spacer(1, 20))
    
    # Conclusion
    story.append(Paragraph("5. CONCLUSION", styles['Heading2']))
    likelihood = correlation.get('anti_forensic_likelihood', 'Low')
    if likelihood == "High":
        story.append(Paragraph(
            "This image exhibits <b>HIGH</b> likelihood of anti-forensic manipulation. "
            "Multiple indicators were detected.", styles['Normal']
        ))
    elif likelihood == "Medium":
        story.append(Paragraph(
            "This image exhibits <b>MODERATE</b> likelihood of anti-forensic manipulation. "
            "Some indicators were detected.", styles['Normal']
        ))
    else:
        story.append(Paragraph(
            "This image exhibits <b>LOW</b> likelihood of obvious anti-forensic manipulation.", styles['Normal']
        ))
    
    story.append(Spacer(1, 25))
    story.append(Paragraph(
        "<i>Report generated by DeepFake Anti-Forensics Demo Tool.</i>",
        ParagraphStyle('Footer', parent=styles['Normal'], fontSize=8, textColor=colors.grey)
    ))
    
    doc.build(story)
    return output_path


# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    st.set_page_config(
        page_title="DeepFake Anti-Forensics Tool",
        page_icon="🔍",
        layout="wide"
    )
    
    # Header
    st.title("🔍 DeepFake Anti-Forensics Demo")
    st.markdown("### Rule-based forensic analysis for detecting anti-forensic techniques")
    st.markdown("---")
    
    # Sidebar info
    with st.sidebar:
        st.header("About")
        st.markdown("""
        **Anti-Forensic Techniques Detected:**
        
        1. **Metadata Stripping** - Missing EXIF data
        2. **Compression Artifacts** - Multiple JPEG compressions
        3. **Resizing/Resampling** - Interpolation patterns
        4. **Noise Smoothing** - Blur/smoothing operations
        
        ---
        
        This is a **demo MVP** for hackathon purposes.
        Results should be interpreted by qualified forensic experts.
        """)
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload an image to analyze (JPG/PNG)",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )
    
    if uploaded_file is not None:
        # Save uploaded file
        file_id = str(uuid.uuid4())
        file_ext = os.path.splitext(uploaded_file.name)[1] or ".jpg"
        file_path = UPLOAD_DIR / f"{file_id}{file_ext}"
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Analyze
        with st.spinner("Analyzing image..."):
            # Compute hash
            file_hash = compute_sha256(str(file_path))
            
            # Extract metadata
            metadata = extract_metadata(str(file_path))
            
            # Run detectors
            findings = [
                detect_metadata_stripping(metadata),
                detect_compression_artifacts(str(file_path)),
                detect_resizing(str(file_path)),
                detect_noise_smoothing(str(file_path))
            ]
            
            # Correlation
            correlation = compute_correlation(findings)
            
            # File info
            file_size = os.path.getsize(file_path)
            file_info = {
                "filename": uploaded_file.name,
                "size_bytes": file_size,
                "width": metadata.get("image_info", {}).get("width"),
                "height": metadata.get("image_info", {}).get("height"),
                "format": metadata.get("image_info", {}).get("format")
            }
            
            # Generate PDF report
            report_filename = f"report_{file_id}.pdf"
            report_path = REPORT_DIR / report_filename
            
            generate_pdf_report(
                file_path=str(file_path),
                file_hash=file_hash,
                file_info=file_info,
                metadata=metadata,
                findings=findings,
                correlation=correlation,
                output_path=str(report_path)
            )
        
        # Display results
        st.markdown("---")
        
        # Score section
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Authenticity Score")
            
            score = correlation["authenticity_score"]
            likelihood = correlation["anti_forensic_likelihood"]
            
            if score >= 70:
                score_color = "green"
            elif score >= 40:
                score_color = "orange"
            else:
                score_color = "red"
            
            st.markdown(
                f"<h1 style='text-align: center; color: {score_color}; font-size: 72px; margin: 0;'>{score:.1f}%</h1>",
                unsafe_allow_html=True
            )
            
            likelihood_color = {"Low": "green", "Medium": "orange", "High": "red"}[likelihood]
            st.markdown(
                f"<p style='text-align: center;'><span style='background-color: {likelihood_color}; color: white; padding: 10px 25px; border-radius: 25px; font-weight: bold; font-size: 18px;'>{likelihood} Anti-Forensic Likelihood</span></p>",
                unsafe_allow_html=True
            )
        
        with col2:
            st.subheader("File Information")
            st.code(f"Filename: {uploaded_file.name}")
            st.code(f"SHA-256: {file_hash[:16]}...")
            st.code(f"Size: {file_size/1024:.1f} KB")
            st.code(f"Dimensions: {file_info['width']} x {file_info['height']} px")
            st.code(f"Format: {file_info['format']}")
            st.code(f"EXIF: {'Present' if metadata['has_exif'] else 'Not found'}")
        
        st.markdown("---")
        
        # Findings section
        st.subheader("Anti-Forensic Findings")
        
        for i, finding in enumerate(findings, 1):
            with st.expander(f"{i}. {finding['technique']}", expanded=True):
                col_f1, col_f2 = st.columns([1, 3])
                
                with col_f1:
                    if finding["detected"]:
                        st.error(f"⚠️ DETECTED")
                        st.metric("Confidence", f"{finding['confidence']*100:.1f}%")
                    else:
                        st.success("✓ NOT DETECTED")
                
                with col_f2:
                    if finding["evidence"]:
                        st.markdown("**Evidence:**")
                        for ev in finding["evidence"]:
                            st.write(f"• {ev}")
                    
                    if finding["explanation"]:
                        st.markdown(f"_{finding['explanation']}_")
        
        st.markdown("---")
        
        # Download section
        col_d1, col_d2 = st.columns([1, 1])
        
        with col_d1:
            with open(report_path, "rb") as pdf_file:
                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_file,
                    file_name=f"forensic_report_{uploaded_file.name}.pdf",
                    mime="application/pdf"
                )
        
        with col_d2:
            st.info(f"📊 Techniques Detected: {correlation['detection_count']}/{len(findings)}")
        
        st.markdown("---")
        st.caption("This is a demo for hackathon purposes. Results should be interpreted by qualified forensic experts.")
    
    else:
        # Welcome message
        st.info("👆 Upload an image to begin analysis")
        
        st.markdown("### How It Works")
        st.markdown("""
        1. **Upload** an image (JPG/PNG)
        2. **Hash** - SHA-256 forensic hash computed
        3. **Metadata** - EXIF data extracted
        4. **Analyze** - 4 anti-forensic detectors run
        5. **Correlate** - Weighted scoring applied
        6. **Report** - PDF generated with findings
        """)
        
        st.markdown("### Detectable Techniques")
        techniques = [
            ("Metadata Stripping", "Detects removal of EXIF metadata"),
            ("Compression Artifacts", "Identifies JPEG recompression"),
            ("Resizing/Resampling", "Detects interpolation from resizing"),
            ("Noise Smoothing", "Identifies blur/smoothing operations")
        ]
        for tech, desc in techniques:
            st.markdown(f"**• {tech}**: {desc}")


if __name__ == "__main__":
    main()
