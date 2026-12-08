"""model_config.priority: a model's place in its size group

Revision ID: 9a2f6c1d4b7e
Revises: 4c1e0a7b9d2f
Create Date: 2026-12-08 23:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "9a2f6c1d4b7e"
down_revision: Union[str, Sequence[str], None] = "4c1e0a7b9d2f"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("model_config", sa.Column("priority", sa.Integer(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("model_config", "priority")
