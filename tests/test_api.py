import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app


client = TestClient(app)


class TestAPI(unittest.TestCase):

    def test_health_endpoint(self):
        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_successful_image_analysis(self):
        image = Image.new("RGB", (100, 100), color="white")
        image_bytes = io.BytesIO()
        image.save(image_bytes, format="PNG")

        response = client.post(
            "/api/v1/analyze",
            files={
                "file": (
                    "test.png",
                    image_bytes.getvalue(),
                    "image/png",
                )
            },
            data={"script_type": "indus"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "success")
        self.assertEqual(response.json()["script_type"], "indus")

    def test_unsupported_file_extension(self):
        response = client.post(
            "/api/v1/analyze",
            files={
                "file": (
                    "test.txt",
                    b"invalid file",
                    "text/plain",
                )
            },
            data={"script_type": "indus"},
        )

        self.assertEqual(response.status_code, 415)

    def test_corrupted_image(self):
        response = client.post(
            "/api/v1/analyze",
            files={
                "file": (
                    "corrupted.png",
                    b"this is not a real image",
                    "image/png",
                )
            },
            data={"script_type": "indus"},
        )

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()