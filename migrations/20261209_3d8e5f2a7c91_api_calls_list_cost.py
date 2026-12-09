"""api_calls.list_cost_usd: what a call costs at the list price, next to what was charged

Revision ID: 3d8e5f2a7c91
Revises: 9a2f6c1d4b7e
Create Date: 2026-12-09 15:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "3d8e5f2a7c91"
down_revision: Union[str, Sequence[str], None] = "9a2f6c1d4b7e"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("api_calls", sa.Column("list_cost_usd", sa.Double(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("api_calls", "list_cost_usd")
