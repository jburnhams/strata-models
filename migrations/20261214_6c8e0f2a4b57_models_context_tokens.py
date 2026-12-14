"""models.context_tokens: the tokens a model reads at once, where known

Revision ID: 6c8e0f2a4b57
Revises: 5b7d9e1f3a46
Create Date: 2026-12-14 23:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "6c8e0f2a4b57"
down_revision: Union[str, Sequence[str], None] = "5b7d9e1f3a46"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("models", sa.Column("context_tokens", sa.Integer(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("models", "context_tokens")
