"""The audit trail.

Two properties are under test and they are different claims:

1. **Completeness.** A mutation produces exactly one correct audit row, and it
   does so because of where the listener is attached -- not because a route
   remembered to call something. The tests that prove this bypass the HTTP layer
   entirely and mutate through a bare session.
2. **Immutability.** Audit rows cannot be updated or deleted, enforced by
   database triggers rather than by convention.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.exc import OperationalError

from argus.audit.context import AuditActor, use_actor
from argus.audit.listeners import GLOBAL_EXCLUDED_COLUMNS
from argus.db.enums import AuditAction, Role
from argus.db.models.audit import AuditLog
from argus.db.models.conversation import Conversation
from argus.db.models.organization import Organization
from argus.db.models.user import User


async def audit_rows(session, **filters) -> list[AuditLog]:
    statement = select(AuditLog).order_by(AuditLog.id)
    for column, value in filters.items():
        statement = statement.where(getattr(AuditLog, column) == value)
    return list((await session.execute(statement)).scalars().all())


@pytest.fixture
async def session(running_app, tenants):
    factory = running_app.state.session_factory
    async with factory() as s:
        yield s


class TestAutomaticCapture:
    async def test_insert_produces_exactly_one_create_row(self, session, alpha):
        before = len(await audit_rows(session, resource_type="conversation"))
        session.add(
            Conversation(
                org_id=alpha.org.id,
                user_id=alpha.employee_user.id,
                title="Audit me",
                architecture="standard_rag",
            )
        )
        await session.commit()
        rows = await audit_rows(session, resource_type="conversation")
        assert len(rows) == before + 1
        assert rows[-1].action is AuditAction.CREATE

    async def test_the_row_records_the_resource_id(self, session, alpha):
        conversation = Conversation(
            org_id=alpha.org.id,
            user_id=alpha.employee_user.id,
            title="Audit me",
            architecture="standard_rag",
        )
        session.add(conversation)
        await session.commit()
        rows = await audit_rows(session, resource_type="conversation")
        # The id only exists after the flush, which is why the listener is split
        # across before_flush and after_flush.
        assert rows[-1].resource_id == str(conversation.id)

    async def test_update_records_only_the_changed_columns(self, session, alpha):
        user = (
            await session.execute(select(User).where(User.id == alpha.employee_user.id))
        ).scalar_one()
        user.full_name = "Renamed Person"
        await session.commit()

        rows = await audit_rows(session, resource_type="user", action=AuditAction.UPDATE)
        assert len(rows) == 1
        assert rows[0].before_json == {"full_name": alpha.employee_user.full_name}
        assert rows[0].after_json == {"full_name": "Renamed Person"}

    async def test_delete_records_the_previous_state(self, session, alpha):
        conversation = (
            await session.execute(
                select(Conversation).where(Conversation.id == alpha.conversation.id)
            )
        ).scalar_one()
        await session.delete(conversation)
        await session.commit()
        rows = await audit_rows(session, resource_type="conversation", action=AuditAction.DELETE)
        assert len(rows) == 1
        assert rows[0].before_json is not None
        assert rows[0].before_json["title"] == alpha.conversation.title
        assert rows[0].after_json is None

    async def test_touching_without_changing_writes_nothing(self, session, alpha):
        user = (
            await session.execute(select(User).where(User.id == alpha.employee_user.id))
        ).scalar_one()
        user.full_name = user.full_name  # deliberate no-op write
        await session.commit()
        assert await audit_rows(session, resource_type="user", action=AuditAction.UPDATE) == []

    async def test_a_mutation_outside_any_http_request_is_still_audited(self, session, alpha):
        # The whole point of hooking the unit of work: this code path has no
        # route, no middleware and no decorator, and is audited anyway.
        organization = (
            await session.execute(select(Organization).where(Organization.id == alpha.org.id))
        ).scalar_one()
        organization.name = "Renamed Org"
        await session.commit()
        rows = await audit_rows(
            session, resource_type="organization", resource_id=str(alpha.org.id)
        )
        # Two rows: the CREATE written when the test fixture built this tenant --
        # itself proof that a plain script mutation is audited -- and this UPDATE.
        assert [r.action for r in rows] == [AuditAction.CREATE, AuditAction.UPDATE]
        assert rows[1].after_json == {"name": "Renamed Org"}

    async def test_non_auditable_models_do_not_produce_rows(self, session, alpha):
        from argus.db.models.conversation import Message

        before = len(await audit_rows(session))
        session.add(
            Message(
                org_id=alpha.org.id,
                conversation_id=alpha.conversation.id,
                role="user",
                content="not audited as a row change",
            )
        )
        await session.commit()
        # Messages are the record of what happened; the act of asking is audited
        # explicitly as question_asked instead, so hooking them here would double up.
        assert len(await audit_rows(session)) == before


class TestActorAttribution:
    async def test_actor_is_taken_from_the_context(self, session, alpha):
        actor = AuditActor(
            user_id=alpha.admin.id,
            email=alpha.admin.email,
            org_id=alpha.org.id,
            ip_address="203.0.113.9",
            user_agent="pytest",
            request_id="req-audit-1",
        )
        with use_actor(actor):
            session.add(
                Conversation(
                    org_id=alpha.org.id,
                    user_id=alpha.admin.id,
                    title="With actor",
                    architecture="standard_rag",
                )
            )
            await session.commit()
        row = (await audit_rows(session, resource_type="conversation"))[-1]
        assert row.actor_user_id == alpha.admin.id
        assert row.actor_email == alpha.admin.email
        assert row.ip_address == "203.0.113.9"
        assert row.request_id == "req-audit-1"

    async def test_no_actor_is_recorded_honestly_as_null(self, session, alpha):
        session.add(
            Conversation(
                org_id=alpha.org.id,
                user_id=alpha.admin.id,
                title="No actor",
                architecture="standard_rag",
            )
        )
        await session.commit()
        row = (await audit_rows(session, resource_type="conversation"))[-1]
        # Better a null actor than a wrong one: a seed script genuinely has no
        # human behind it.
        assert row.actor_user_id is None


class TestSecretRedaction:
    async def test_password_hash_never_appears_in_an_audit_payload(self, session, alpha):
        user = (
            await session.execute(select(User).where(User.id == alpha.employee_user.id))
        ).scalar_one()
        original = user.password_hash
        user.password_hash = "$argon2id$v=19$m=8,t=1,p=1$newsalt$newhash"  # noqa: S105
        user.full_name = "Also changed"
        await session.commit()

        rows = await audit_rows(session, resource_type="user", action=AuditAction.UPDATE)
        assert len(rows) == 1
        payload = f"{rows[0].before_json}{rows[0].after_json}"
        assert "password_hash" not in payload
        assert original not in payload
        assert "newhash" not in payload
        # The non-sensitive change is still recorded.
        assert rows[0].after_json == {"full_name": "Also changed"}

    def test_the_global_exclusion_list_covers_the_obvious_names(self):
        assert {"password_hash", "key_hash", "token_hash"} <= GLOBAL_EXCLUDED_COLUMNS


class TestAppendOnly:
    async def test_update_is_rejected_by_the_database(self, session, alpha):
        session.add(
            Conversation(
                org_id=alpha.org.id,
                user_id=alpha.admin.id,
                title="Immutable",
                architecture="standard_rag",
            )
        )
        await session.commit()
        row = (await audit_rows(session))[-1]

        with pytest.raises(OperationalError) as excinfo:
            await session.execute(
                update(AuditLog).where(AuditLog.id == row.id).values(actor_email="forged@x")
            )
        assert "append-only" in str(excinfo.value)
        await session.rollback()

    async def test_delete_is_rejected_by_the_database(self, session, alpha):
        session.add(
            Conversation(
                org_id=alpha.org.id,
                user_id=alpha.admin.id,
                title="Immutable",
                architecture="standard_rag",
            )
        )
        await session.commit()
        row = (await audit_rows(session))[-1]

        with pytest.raises(OperationalError) as excinfo:
            await session.execute(text("DELETE FROM audit_log WHERE id = :i"), {"i": row.id})
        assert "append-only" in str(excinfo.value)
        await session.rollback()

    async def test_the_triggers_are_actually_installed(self, session):
        names = (
            (
                await session.execute(
                    text(
                        "SELECT TRIGGER_NAME FROM information_schema.TRIGGERS "
                        "WHERE TRIGGER_SCHEMA = DATABASE() AND EVENT_OBJECT_TABLE = 'audit_log'"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert set(names) == {"audit_log_no_update", "audit_log_no_delete"}


class TestApiLevelAuditing:
    async def test_a_patch_through_the_api_is_audited(self, client, alpha, headers_for):
        response = await client.patch(
            f"/users/{alpha.employee_user.id}",
            headers=headers_for(alpha.admin),
            json={"role": Role.MANAGER.value},
        )
        assert response.status_code == 200

        listing = await client.get(
            "/audit-log?action=update&resource_type=user", headers=headers_for(alpha.admin)
        )
        items = listing.json()["items"]
        assert len(items) == 1
        assert items[0]["actor_user_id"] == alpha.admin.id
        assert items[0]["resource_id"] == str(alpha.employee_user.id)

    async def test_the_audit_row_carries_the_request_id(self, client, alpha, headers_for):
        response = await client.patch(
            f"/users/{alpha.employee_user.id}",
            headers={**headers_for(alpha.admin), "X-Request-ID": "audit-correlation"},
            json={"is_active": False},
        )
        assert response.status_code == 200
        listing = await client.get("/audit-log?action=update", headers=headers_for(alpha.admin))
        assert listing.json()["items"][0]["request_id"] == "audit-correlation"

    async def test_a_permission_denial_is_audited_despite_the_failed_request(
        self, client, alpha, headers_for
    ):
        denied = await client.get("/audit-log", headers=headers_for(alpha.employee_user))
        assert denied.status_code == 403

        listing = await client.get(
            "/audit-log?action=permission_denied", headers=headers_for(alpha.admin)
        )
        items = listing.json()["items"]
        # The request that produced this was rolled back. The denial survives
        # because it is written in its own transaction -- which is the point.
        assert len(items) == 1
        assert items[0]["actor_user_id"] == alpha.employee_user.id
        assert items[0]["resource_id"] == "/audit-log"

    async def test_creating_a_conversation_through_the_api_is_audited(
        self, client, alpha, headers_for
    ):
        created = await client.post(
            "/conversations",
            headers=headers_for(alpha.employee_user),
            json={"title": "New thread", "architecture": "agentic_rag"},
        )
        assert created.status_code == 201
        listing = await client.get(
            "/audit-log?action=create&resource_type=conversation",
            headers=headers_for(alpha.admin),
        )
        ids = [item["resource_id"] for item in listing.json()["items"]]
        assert str(created.json()["id"]) in ids
