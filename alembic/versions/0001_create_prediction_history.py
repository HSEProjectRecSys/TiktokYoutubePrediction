"""Create prediction history.

Revision ID: 0001
Revises:
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "prediction_history",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("model_version", sa.String(length=100), nullable=False),
        sa.Column("predicted_views", sa.Float(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("features", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_prediction_history_created_at", "prediction_history", ["created_at"], unique=False
    )
    op.create_index(
        "ix_prediction_history_model_version", "prediction_history", ["model_version"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_prediction_history_model_version", table_name="prediction_history")
    op.drop_index("ix_prediction_history_created_at", table_name="prediction_history")
    op.drop_table("prediction_history")
