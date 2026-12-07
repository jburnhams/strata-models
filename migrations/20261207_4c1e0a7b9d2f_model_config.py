"""add the model_config table (size group and capabilities per model)

Revision ID: 4c1e0a7b9d2f
Revises: ef5cef82bcbc
Create Date: 2026-12-07 07:40:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "4c1e0a7b9d2f"
down_revision: Union[str, Sequence[str], None] = "ef5cef82bcbc"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "model_config",
        sa.Column("key", sa.String(length=128), nullable=False),
        sa.Column("size", sa.String(length=16), nullable=False),
        sa.Column("capabilities", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.Double(), nullable=False),
        sa.Column("edited", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.ForeignKeyConstraint(
            ["key"], ["models.key"], name=op.f("fk_model_config_key_models"), onupdate="CASCADE", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("key", name=op.f("pk_model_config")),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("model_config")
