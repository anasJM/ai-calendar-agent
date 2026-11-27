from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openai import OpenAI
from typing import Optional
from datetime import datetime
from zoneinfo import ZoneInfo
import os

# load .env
load_dotenv(Path(__file__).with_name(".env"))

# get enviroment variables
api_key = os.getenv("NVIDIA_API_KEY")
base_url = os.getenv("BASE_URL")
model = os.getenv("MODEL")

# checking for api key and model
if not api_key:
    raise RuntimeError("Set NVIDIA_API_KEY in ai-service/.env")

if not model:
    raise RuntimeError("Set MODEL in ai_service/.env")

# instantiate the OpenAI model 
client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)

# Event extraction schema
class EventExtraction(BaseModel):
    description: str = Field(description="Raw description of the event")
    is_calendar_event: bool = Field(
        description="Whether this text describes a calendar event"
    )
    confidence_score: float = Field(description="Confidence score between 0 and 1")

class EventDetails(BaseModel):
    name: str = Field(description="Name of the event")
    date: str = Field(
        description="Date of the event. Use ISO 8601 to format this value."
    )
    time: str = Field(description="time of the event. Use ISO 8601 to format this value.")
    duration_minutes: int = Field(description="Expected duration in minutes")
    participants: list[str] = Field(description="List of participants")

# Event confirmation schema
class EventConfirmation(BaseModel):
    confirmation_message: str = Field(
        description="Natural language confirmation message"
    )
    calendar_link: Optional[str] = Field(
        description="Generated calendar link if applicable"
    )

# extrat event info function
def extract_event_info(user_input: str) -> EventExtraction:
    today = datetime.now()
    date_context = (
        f"Today is {today.strftime('%A, %B %d, %Y')}. "
        f"The current time is {today.strftime('%H:%M')}. "
    )

    completion = client.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": f"{date_context}. Analyze if the text describes a calendar event"
            },
            {
                "role": "user",
                "content": user_input
            }
        ],
        response_format=EventExtraction
    )

    result = completion.choices[0].message.parsed
    return result

# parse event details
def extract_event_details(description: str) -> EventDetails:
    today = datetime.now()
    date_context = (
            f"Today is {today.strftime('%A, %B %d, %Y')}. "
            f"The current time is {today.strftime('%H:%M')}. "
    )

    completion = client.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": f"{date_context}. Extract detailed event information. When dates reference 'next Tuesday' or similar relative dates, use this current date as reference. includ bullet points for details"
            },
            {
                "role": "user",
                "content": description
            }
        ],
        response_format=EventDetails
    )

    result = completion.choices[0].message.parsed
    return result

# generate confirmation
def generate_confirmation(event_details: EventDetails) -> EventConfirmation:
    completion = client.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Generate a natural and clear confirmation message for the event. Sign of with your name; Alexa. "
                "if no calendar link, don't invent one."
                "use bullet points for details"
            },
            {
                "role": "user",
                "content": str(event_details.model_dump())
            }
        ],
        response_format=EventConfirmation
    )

    result = completion.choices[0].message.parsed
    return result

# process calendar request
def process_calendar_request(user_input: str) -> Optional[EventConfirmation]:
    initial_extraction = extract_event_info(user_input)

    if not initial_extraction.is_calendar_event or initial_extraction.confidence_score < 0.7:
        return None

    event_details = extract_event_details(initial_extraction.description)
    confirmation = generate_confirmation(event_details)

    return confirmation

# test the workflow
user_input = "let's schedule a 1h team meeting next monday 30 december at 10:00 in the morning with Mohamed and Said to discuss the project roadmap"

result = process_calendar_request(user_input)
if result:
    print(f"Confirmation: {result.confirmation_message}")
    if result.calendar_link:
        print(f"Calendar link: {result.calendar_link}")
else:
    print(f"this doesn't seem to be an calendar event request")