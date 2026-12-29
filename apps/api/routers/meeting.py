from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.schemas.meeting import (
    MeetingActionRequest,
    MeetingConfirmRequest,
    MeetingCreateRequest,
    MeetingRescheduleRequest,
    MeetingResponse,
)
from sales_assistant.infrastructure.database.session import get_db_session
from sales_assistant.modules.conversation.meeting_management_service import (
    MeetingManagementService,
)

router = APIRouter(
    prefix="/api/v1/meetings",
    tags=["Meetings"],
)


def get_meeting_service(
    session: AsyncSession = Depends(get_db_session),
) -> MeetingManagementService:
    return MeetingManagementService(session)


async def commit_or_raise(
    session: AsyncSession,
) -> None:
    try:
        await session.commit()
    except SQLAlchemyError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed.",
        ) from exc



async def execute_meeting_operation(
    session: AsyncSession,
    operation,
):
    try:
        result = await operation()

        await session.commit()

        # Reload server-generated fields such as updated_at
        # before FastAPI serializes the ORM object.
        await session.refresh(result)

        return result

    except ValueError as exc:
        await session.rollback()

        message = str(exc)
        error_status = (
            status.HTTP_404_NOT_FOUND
            if "not found" in message.lower()
            else status.HTTP_400_BAD_REQUEST
        )

        raise HTTPException(
            status_code=error_status,
            detail=message,
        ) from exc

    except SQLAlchemyError as exc:
        await session.rollback()

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed.",
        ) from exc


    except SQLAlchemyError as exc:
        await session.rollback()

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed.",
        ) from exc


# --------------------------------------------------
# CREATE MEETING REQUEST
# --------------------------------------------------


@router.post(
    "",
    response_model=MeetingResponse,
    status_code=status.HTTP_201_CREATED,
)
async def request_meeting(
    request: MeetingCreateRequest,
    session: AsyncSession = Depends(get_db_session),
    service: MeetingManagementService = Depends(get_meeting_service),
):
    meeting = await execute_meeting_operation(
        session,
        lambda: service.request_meeting(
            customer_id=request.customer_id,
            lead_id=request.lead_id,
            conversation_id=request.conversation_id,
            preferred_datetime=request.preferred_datetime,
            meeting_method=request.meeting_method,
            timezone_name=request.timezone,
            duration_minutes=request.duration_minutes,
            customer_notes=request.customer_notes,
        ),
    )

    return meeting


# --------------------------------------------------
# GET MEETING
# --------------------------------------------------


@router.get(
    "/{meeting_id}",
    response_model=MeetingResponse,
)
async def get_meeting(
    meeting_id: UUID,
    service: MeetingManagementService = Depends(get_meeting_service),
):
    try:
        return await service.get_meeting(meeting_id)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


# --------------------------------------------------
# GET CUSTOMER MEETINGS
# --------------------------------------------------


@router.get(
    "/customer/{customer_id}",
    response_model=list[MeetingResponse],
)
async def get_customer_meetings(
    customer_id: UUID,
    service: MeetingManagementService = Depends(get_meeting_service),
):
    try:
        return await service.get_customer_meetings(customer_id)

    except ValueError as exc:
        error_status = (
            status.HTTP_404_NOT_FOUND
            if "not found" in str(exc).lower()
            else status.HTTP_400_BAD_REQUEST
        )

        raise HTTPException(
            status_code=error_status,
            detail=str(exc),
        ) from exc


# --------------------------------------------------
# CONFIRM MEETING
# --------------------------------------------------


@router.patch(
    "/{meeting_id}/confirm",
    response_model=MeetingResponse,
)
async def confirm_meeting(
    meeting_id: UUID,
    request: MeetingConfirmRequest,
    session: AsyncSession = Depends(get_db_session),
    service: MeetingManagementService = Depends(get_meeting_service),
):
    return await execute_meeting_operation(
        session,
        lambda: service.confirm_meeting(
            meeting_id=meeting_id,
            scheduled_datetime=request.scheduled_datetime,
            executive_name=request.executive_name,
            executive_email=request.executive_email,
            meeting_link=request.meeting_link,
        ),
    )


# --------------------------------------------------
# RESCHEDULE MEETING
# --------------------------------------------------


@router.patch(
    "/{meeting_id}/reschedule",
    response_model=MeetingResponse,
)
async def reschedule_meeting(
    meeting_id: UUID,
    request: MeetingRescheduleRequest,
    session: AsyncSession = Depends(get_db_session),
    service: MeetingManagementService = Depends(get_meeting_service),
):
    return await execute_meeting_operation(
        session,
        lambda: service.reschedule_meeting(
            meeting_id=meeting_id,
            new_datetime=request.new_datetime,
            meeting_link=request.meeting_link,
        ),
    )


# --------------------------------------------------
# CANCEL MEETING
# --------------------------------------------------


@router.patch(
    "/{meeting_id}/cancel",
    response_model=MeetingResponse,
)
async def cancel_meeting(
    meeting_id: UUID,
    request: MeetingActionRequest,
    session: AsyncSession = Depends(get_db_session),
    service: MeetingManagementService = Depends(get_meeting_service),
):
    return await execute_meeting_operation(
        session,
        lambda: service.cancel_meeting(
            meeting_id=meeting_id,
            internal_notes=request.internal_notes,
        ),
    )


# --------------------------------------------------
# COMPLETE MEETING
# --------------------------------------------------


@router.patch(
    "/{meeting_id}/complete",
    response_model=MeetingResponse,
)
async def complete_meeting(
    meeting_id: UUID,
    request: MeetingActionRequest,
    session: AsyncSession = Depends(get_db_session),
    service: MeetingManagementService = Depends(get_meeting_service),
):
    return await execute_meeting_operation(
        session,
        lambda: service.complete_meeting(
            meeting_id=meeting_id,
            internal_notes=request.internal_notes,
        ),
    )
