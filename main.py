import json
import os
import re
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

app = FastAPI(title="Weather Virtual Assistant")

OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
DEFAULT_CITY = "Bogota"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pregunta del usuario")


class AskResponse(BaseModel):
    answer: str
    city: str
    weather: dict[str, Any]


def extract_city_from_question(question: str) -> str:
    pattern = r"\b(?:en|in)\s+([A-Za-zÀ-ÿ'\- ]{2,})"
    match = re.search(pattern, question, re.IGNORECASE)
    if not match:
        return DEFAULT_CITY

    city = match.group(1).strip(" ?!.,")
    city = re.split(r"\b(?:hoy|ahora|manana|mañana|today|now)\b", city, flags=re.IGNORECASE)[0].strip()
    return city or DEFAULT_CITY


def get_required_env_var(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise HTTPException(status_code=500, detail=f"Falta variable de entorno: {name}")
    return value


async def get_weather(city: str, openweather_api_key: str) -> dict[str, Any]:
    params = {
        "q": city,
        "appid": openweather_api_key,
        "units": "metric",
        "lang": "es",
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(OPENWEATHER_URL, params=params)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="No se pudo consultar OpenWeatherMap") from exc

    if response.status_code != 200:
        raise HTTPException(status_code=502, detail="OpenWeatherMap devolvio un error")

    payload = response.json()

    if "main" not in payload or "weather" not in payload or not payload["weather"]:
        raise HTTPException(status_code=502, detail="Respuesta de OpenWeatherMap invalida")

    return {
        "city": payload.get("name", city),
        "description": payload["weather"][0].get("description", ""),
        "temperature_c": payload["main"].get("temp"),
        "feels_like_c": payload["main"].get("feels_like"),
        "humidity_pct": payload["main"].get("humidity"),
        "wind_speed_mps": payload.get("wind", {}).get("speed"),
    }


def generate_conversational_answer(question: str, weather_data: dict[str, Any], openai_api_key: str) -> str:
    client = OpenAI(api_key=openai_api_key)

    system_prompt = (
        "Eres un asistente virtual del clima. Responde en espanol con un tono conversacional, "
        "claro y breve. Usa los datos del clima proporcionados y evita inventar informacion."
    )
    user_prompt = (
        f"Pregunta del usuario: {question}\n"
        f"Datos del clima: {json.dumps(weather_data, ensure_ascii=False)}"
    )

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="No se pudo generar la respuesta con OpenAI") from exc

    answer = completion.choices[0].message.content if completion.choices else None
    if not answer:
        raise HTTPException(status_code=502, detail="OpenAI devolvio una respuesta vacia")

    return answer.strip()


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest) -> AskResponse:
    openai_api_key = get_required_env_var("OPENAI_API_KEY")
    openweather_api_key = get_required_env_var("OPENWEATHER_API_KEY")

    city = extract_city_from_question(payload.question)
    weather_data = await get_weather(city=city, openweather_api_key=openweather_api_key)
    answer = generate_conversational_answer(
        question=payload.question,
        weather_data=weather_data,
        openai_api_key=openai_api_key,
    )

    return AskResponse(
        answer=answer,
        city=weather_data["city"],
        weather=weather_data,
    )
