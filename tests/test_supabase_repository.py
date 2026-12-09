from types import SimpleNamespace

import pytest

from app.data.repositories.supabase_repository import SupabaseRepository


class FakeQuery:
    def __init__(self, data):
        self.data = data
        self.limit_value = None
        self.upsert_payload = None
        self.conflict = None

    def select(self, _columns):
        return self

    def limit(self, value):
        self.limit_value = value
        return self

    def upsert(self, payload, on_conflict=None):
        self.upsert_payload = payload
        self.conflict = on_conflict
        return self

    def execute(self):
        return SimpleNamespace(data=self.data)


class FakeClient:
    def __init__(self, data=None):
        self.data = data or []
        self.last_query = None

    def table(self, _name):
        self.last_query = FakeQuery(self.data)
        return self.last_query


def test_list_rows_reads_allowlisted_table_with_limit():
    client = FakeClient([{"canonical_name": "Bologna"}])
    repository = SupabaseRepository(client)

    result = repository.list_rows("teams", limit=25)

    assert result == [{"canonical_name": "Bologna"}]
    assert client.last_query.limit_value == 25


def test_upsert_rows_passes_payload_and_conflict_target():
    client = FakeClient([{"provider_match_id": "abc"}])
    repository = SupabaseRepository(client)

    result = repository.upsert_rows(
        "match_sources",
        [{"provider": "example", "provider_match_id": "abc"}],
        on_conflict="provider,provider_match_id",
    )

    assert result == [{"provider_match_id": "abc"}]
    assert client.last_query.upsert_payload == [
        {"provider": "example", "provider_match_id": "abc"}
    ]
    assert client.last_query.conflict == "provider,provider_match_id"


def test_repository_rejects_noncanonical_table():
    repository = SupabaseRepository(FakeClient())

    with pytest.raises(ValueError, match="Unsupported DFIS table"):
        repository.list_rows("matches_history")


def test_repository_rejects_unbounded_page_size():
    repository = SupabaseRepository(FakeClient())

    with pytest.raises(ValueError, match="limit"):
        repository.list_rows("teams", limit=5000)


def test_empty_upsert_is_a_noop():
    client = FakeClient()
    repository = SupabaseRepository(client)

    assert repository.upsert_rows("teams", []) == []
    assert client.last_query is None
