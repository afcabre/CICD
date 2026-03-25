import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

import main


class TestMain(unittest.TestCase):
    def test_ask_endpoint_with_mocked_apis(self) -> None:
        client = TestClient(main.app)

        weather_payload = {
            "name": "Madrid",
            "main": {
                "temp": 21.3,
                "feels_like": 20.8,
                "humidity": 40,
            },
            "weather": [{"description": "cielo despejado"}],
            "wind": {"speed": 3.5},
        }

        weather_response = MagicMock()
        weather_response.status_code = 200
        weather_response.json.return_value = weather_payload

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-openai-key", "OPENWEATHER_API_KEY": "test-weather-key"},
            clear=False,
        ):
            with patch("main.httpx.AsyncClient.get", new=AsyncMock(return_value=weather_response)) as mock_get:
                with patch("main.OpenAI") as mock_openai_class:
                    mock_openai_client = MagicMock()
                    mock_openai_class.return_value = mock_openai_client

                    completion = MagicMock()
                    choice = MagicMock()
                    choice.message.content = "En Madrid hay cielo despejado y una temperatura de 21.3°C."
                    completion.choices = [choice]
                    mock_openai_client.chat.completions.create.return_value = completion

                    response = client.post("/ask", json={"question": "Como esta el clima en Madrid hoy?"})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["city"], "Madrid")
        self.assertIn("Madrid", body["answer"])
        self.assertEqual(body["weather"]["temperature_c"], 21.3)
        mock_get.assert_awaited_once()
        mock_openai_client.chat.completions.create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
