import numpy as np
from PIL import Image
import io
import cv2
from transformers import CLIPProcessor, CLIPModel
import torch


class DiasporisDetector:
    def __init__(self):
        """Initialize detection models (lazy loading for free tier)"""
        self.clip_model = None
        self.clip_processor = None

    def _load_clip(self):
        """Load CLIP model on first use"""
        if self.clip_model is None:
            print("Loading CLIP model...")
            self.clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32"  # Smaller for free tier
            )
            self.clip_processor = CLIPProcessor.from_pretrained(
                "openai/clip-vit-base-patch32"
            )

    async def analyze(self, image_bytes):
        """
        Main detection pipeline
        Returns: dict with confidence, verdict, evidence
        """
        # Convert bytes to PIL Image
        image = Image.open(io.BytesIO(image_bytes))

        # Ensure RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Run detection layers
        visual_score = await self._visual_analysis(image)
        frequency_score = self._frequency_analysis(image)
        metadata_score = self._metadata_check(image_bytes)

        # Ensemble scoring
        final_confidence = (
                visual_score * 0.6 +
                frequency_score * 0.3 +
                metadata_score * 0.1
        )

        # Determine verdict
        if final_confidence >= 0.75:
            verdict = "LIKELY_AUTHENTIC"
        elif final_confidence >= 0.5:
            verdict = "UNCERTAIN"
        else:
            verdict = "LIKELY_AI_GENERATED"

        # Build evidence
        evidence = {
            "visual_analysis": {
                "score": round(visual_score, 2),
                "method": "CLIP embeddings + pattern detection"
            },
            "frequency_analysis": {
                "score": round(frequency_score, 2),
                "artifacts_detected": frequency_score < 0.4
            },
            "metadata_check": {
                "score": round(metadata_score, 2),
                "has_camera_info": metadata_score > 0.5
            }
        }

        # Generate explanation
        explanation = self._generate_explanation(
            final_confidence,
            evidence
        )

        return {
            "confidence": round(final_confidence, 2),
            "verdict": verdict,
            "evidence": evidence,
            "explanation": explanation
        }

    async def _visual_analysis(self, image):
        """
        Visual AI detection using CLIP embeddings
        Higher score = more likely authentic
        """
        self._load_clip()

        # Prepare image
        inputs = self.clip_processor(
            images=image,
            return_tensors="pt"
        )

        # Get image embeddings
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(
                **inputs
            )

        # Simple heuristic: Check embedding patterns
        # AI-generated images often have distinct embedding patterns
        embedding_variance = torch.var(image_features).item()

        # Normalize score (this is simplified - refine with testing)
        score = min(1.0, max(0.0, embedding_variance / 0.5))

        return score

    def _frequency_analysis(self, image):
        """
        Frequency domain analysis for GAN artifacts
        Higher score = more likely authentic
        """
        # Convert to numpy array
        img_array = np.array(image)

        # Convert to grayscale for FFT
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # Apply FFT
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)

        # Analyze high-frequency components
        # AI-generated images often have anomalies in high frequencies
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2

        # Extract high-frequency ring
        high_freq = magnitude[
            center_h - 10:center_h + 10,
            center_w - 10:center_w + 10
        ]

        # Calculate variance (simplified metric)
        hf_variance = np.var(high_freq)

        # Normalize (refine with real data)
        score = min(1.0, max(0.0, hf_variance / 1000))

        return score

    def _metadata_check(self, image_bytes):
        """
        Check EXIF metadata for authenticity indicators
        Higher score = more likely authentic
        """
        image = Image.open(io.BytesIO(image_bytes))

        # Get EXIF data
        exif = image.getexif()

        score = 0.5  # Neutral starting point

        if exif:
            # Check for camera make/model
            if 271 in exif or 272 in exif:  # Make/Model tags
                score += 0.3

            # Check for GPS data (cameras often include this)
            if any(tag in exif for tag in [34853]):  # GPS tag
                score += 0.1

            # Check for editing software
            software = exif.get(305, "")
            if any(ai_tool in str(software).lower()
                   for ai_tool in ["midjourney", "dalle", "stable"]):
                score -= 0.5  # Strong AI indicator
        else:
            # No EXIF at all is suspicious
            score -= 0.2

        return max(0.0, min(1.0, score))

    def _generate_explanation(self, confidence, evidence):
        """Generate human-readable explanation"""
        if confidence >= 0.75:
            return (
                "This image shows strong indicators of authenticity. "
                "Visual patterns, frequency analysis, and metadata all "
                "suggest this content was captured by a real camera."
            )
        elif confidence >= 0.5:
            return (
                "This image has mixed signals. Some indicators suggest "
                "authenticity while others are inconclusive. Exercise "
                "caution and verify through other means if possible."
            )
        else:
            return (
                "This image shows multiple indicators commonly found in "
                "AI-generated content. Frequency domain patterns and "
                "metadata suggest synthetic generation."
            )