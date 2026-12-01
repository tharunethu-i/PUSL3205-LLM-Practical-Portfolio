
import os
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.tools import tool


# Google Calendar configuration
BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
TIMEZONE = ZoneInfo("Asia/Colombo")


def get_calendar_service():
    """Authenticate and connect to Google Calendar."""

    creds = None

    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(
            str(TOKEN_FILE), SCOPES
        )

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())

    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            str(CREDENTIALS_FILE), SCOPES
        )
        creds = flow.run_local_server(port=0)

    TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    return build("calendar", "v3", credentials=creds)


@tool
def create_calendar_event(
    summary: str,
    start_datetime: str,
    end_datetime: str,
    description: str = ""
) -> str:
    """Create a Google Calendar event.
    Datetimes must use YYYY-MM-DDTHH:MM format in Sri Lanka time.
    """

    try:
        start = datetime.fromisoformat(start_datetime)
        end = datetime.fromisoformat(end_datetime)

        if start.tzinfo is None:
            start = start.replace(tzinfo=TIMEZONE)

        if end.tzinfo is None:
            end = end.replace(tzinfo=TIMEZONE)

        if end <= start:
            return "Error: End time must be after start time."

        service = get_calendar_service()

        event = {
            "summary": summary,
            "description": description,
            "start": {
                "dateTime": start.isoformat(),
                "timeZone": "Asia/Colombo"
            },
            "end": {
                "dateTime": end.isoformat(),
                "timeZone": "Asia/Colombo"
            }
        }

        created_event = service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        return (
            f"Event created successfully: {created_event.get('summary')}\n"
            f"Event link: {created_event.get('htmlLink')}"
        )

    except Exception as e:
        return f"Calendar error: {str(e)}"


@tool
def get_todays_schedule() -> str:
    """Retrieve today's events from the primary Google Calendar."""

    try:
        service = get_calendar_service()

        now = datetime.now(TIMEZONE)
        start_of_day = datetime.combine(
            now.date(), time.min, tzinfo=TIMEZONE
        )
        end_of_day = start_of_day + timedelta(days=1)

        events_result = service.events().list(
            calendarId="primary",
            timeMin=start_of_day.isoformat(),
            timeMax=end_of_day.isoformat(),
            maxResults=50,
            singleEvents=True,
            orderBy="startTime"
        ).execute()

        events = events_result.get("items", [])

        if not events:
            return "You have no events scheduled for today."

        results = ["Today's Google Calendar schedule:"]

        for event in events:
            start = event["start"].get(
                "dateTime", event["start"].get("date")
            )
            results.append(
                f"- {event.get('summary', 'Untitled event')} | {start}"
            )

        return "\n".join(results)

    except Exception as e:
        return f"Calendar error: {str(e)}"
