"""model_config.size holds several groups, comma-separated (`small,small-fast`): a wider column

Revision ID: 9f3c5d7e1a80
Revises: 8e2b4c6d0f79
Create Date: 2026-12-21 19:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "9f3c5d7e1a80"
down_revision: Union[str, Sequence[str], None] = "8e2b4c6d0f79"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("model_config") as batch:  # batch: SQLite (the tests) cannot alter a column in place
        batch.alter_column("size", existing_type=sa.String(length=16), type_=sa.String(length=64), existing_nullable=False)


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("model_config") as batch:
        batch.alter_column("size", existing_type=sa.String(length=64), type_=sa.String(length=16), existing_nullable=False)
