from __future__ import annotations

import pytest

from app.jobs.learn_team_strength import learn_completed_matches


class Response:
    def __init__(self, data):
        self.data = data


class Rpc:
    def __init__(self, db, name, params):
        self.db = db
        self.name = name
        self.params = params

    def execute(self):
        self.db.calls.append((self.name, self.params))
        return Response(self.db.result)


class Database:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def rpc(self, name, params):
        return Rpc(self, name, params)


def test_learning_job_calls_bounded_database_rpc_and_normalizes_summary():
    db = Database({"applied": 12, "skipped_invalid": 2, "remaining": 7})

    result = learn_completed_matches(db=db, batch_size=25)

    assert result == {"applied": 12, "skipped_invalid": 2, "remaining": 7}
    assert db.calls == [("dfis_learn_completed_matches", {"p_limit": 25})]


def test_learning_job_rejects_unbounded_batch_before_database_call():
    db = Database({})

    with pytest.raises(ValueError, match="between 1 and 200"):
        learn_completed_matches(db=db, batch_size=201)

    assert db.calls == []


def test_learning_job_rejects_invalid_rpc_response():
    db = Database(None)

    with pytest.raises(RuntimeError, match="invalid summary"):
        learn_completed_matches(db=db)
