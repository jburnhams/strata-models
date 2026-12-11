"""api_calls.served_by: the vendor that answered a call a routing provider (OpenRouter) sent on

Revision ID: 5b7d9e1f3a46
Revises: 3d8e5f2a7c91
Create Date: 2026-12-11 23:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "5b7d9e1f3a46"
down_revision: Union[str, Sequence[str], None] = "3d8e5f2a7c91"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("api_calls", sa.Column("served_by", sa.String(length=64), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("api_calls", "served_by")
