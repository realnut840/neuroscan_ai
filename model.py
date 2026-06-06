import os
import numpy as np
from PIL import Image

try:
    import tensorflow as tf
    from tensorflow.keras.applications import EfficientNetB0
    from tensorflow.keras import layers, Model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

MODEL_WEIGHTS = "brain_tumor_model.weights.h5"
IMG_SIZE = 224


class BrainTumorClassifier:
    def __init__(self):
        self.demo_mode = True
        self.backend = "heuristic"
        self.model = None

        if TF_AVAILABLE:
            try:
                self.model = self._build_tf_model()
                if os.path.exists(MODEL_WEIGHTS):
                    self.model.load_weights(MODEL_WEIGHTS)
                    self.demo_mode = False
                    self.backend = "tensorflow"
                else:
                    self.backend = "tensorflow-untrained"
            except Exception:
                pass

    def _build_tf_model(self):
        base = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
        )
        base.trainable = False

        inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
        x = base(inp, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        out = layers.Dense(1, activation="sigmoid")(x)

        model = Model(inp, out)
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy", "AUC"],
        )
        return model

    def _load_image(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    def _extract_features(self, img: Image.Image) -> dict:
        arr = np.array(img, dtype=np.float32) / 255.0
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        h, w = gray.shape

        # Left–right asymmetry (brain midline deviation proxy)
        left = gray[:, : w // 2]
        right = np.fliplr(gray[:, w // 2 : w // 2 + w // 2])
        asymmetry = float(np.abs(left - right).mean())

        # Intensity statistics
        mean_int = float(gray.mean())
        std_int = float(gray.std())
        high_ratio = float((gray > 0.75).mean())  # bright lesion proxy

        # Edge density via finite difference gradient
        gy = np.diff(gray, axis=0)
        gx = np.diff(gray, axis=1)
        edge_density = float(np.sqrt(gy[:, :-1] ** 2 + gx[:-1, :] ** 2).mean())

        # Local texture variance (8×8 sliding window)
        try:
            from numpy.lib.stride_tricks import sliding_window_view
            wins = sliding_window_view(gray, (8, 8))
            local_var = float(wins.var(axis=(-2, -1)).mean())
        except Exception:
            local_var = float(std_int**2)

        return {
            "asymmetry": asymmetry,
            "mean_intensity": mean_int,
            "std_intensity": std_int,
            "high_intensity_ratio": high_ratio,
            "edge_density": edge_density,
            "local_variance": local_var,
        }

    def _heuristic_score(self, f: dict) -> float:
        # Calibrated linear combination → sigmoid; NOT clinically validated
        logit = (
            f["asymmetry"] * 2.5
            + f["high_intensity_ratio"] * 3.0
            + f["edge_density"] * 4.0
            + f["local_variance"] * 5.0
            + (1.0 - f["mean_intensity"]) * 0.5
            - 1.5
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        return float(np.clip(prob, 0.03, 0.97))

    def predict(self, image_path: str) -> dict:
        img = self._load_image(image_path)
        features = self._extract_features(img)

        if self.backend == "tensorflow" and self.model is not None:
            arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, 0)
            prob = float(self.model.predict(arr, verbose=0)[0][0])
        else:
            prob = self._heuristic_score(features)

        return self._build_result(prob, features)

    def _build_result(self, prob: float, features: dict) -> dict:
        malignant = round(prob * 100, 1)
        benign = round((1.0 - prob) * 100, 1)

        if malignant >= 65:
            risk, risk_label = "high", "High Risk"
            recommendation = (
                "Immediate consultation with a neuro-oncologist is strongly advised. "
                "Additional imaging studies (MRI with contrast, PET scan) and tissue "
                "biopsy may be necessary for a definitive diagnosis."
            )
        elif malignant >= 35:
            risk, risk_label = "moderate", "Moderate Risk"
            recommendation = (
                "Further diagnostic evaluation is recommended. Consider follow-up MRI "
                "with contrast enhancement and specialist consultation for a "
                "comprehensive assessment."
            )
        else:
            risk, risk_label = "low", "Low Risk"
            recommendation = (
                "Findings suggest benign characteristics. Regular monitoring with "
                "periodic imaging follow-up is recommended. Consult your healthcare "
                "provider for personalised guidance."
            )

        return {
            "malignant": malignant,
            "benign": benign,
            "risk": risk,
            "risk_label": risk_label,
            "recommendation": recommendation,
            "demo_mode": self.demo_mode,
            "backend": self.backend,
            "features": {
                "L–R Asymmetry": f"{features['asymmetry']:.4f}",
                "High Intensity Ratio": f"{features['high_intensity_ratio'] * 100:.1f}%",
                "Edge Density": f"{features['edge_density']:.4f}",
                "Texture Variance": f"{features['local_variance']:.4f}",
                "Mean Intensity": f"{features['mean_intensity']:.4f}",
            },
        }
