"""face_images.rotation, face_images.rotation_source, faces.rotation: quarter turns that make a picture or a face upright

Revision ID: 8e2b4c6d0f79
Revises: 7d1a3b5c9e68
Create Date: 2026-12-19 06:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "8e2b4c6d0f79"
down_revision: Union[str, Sequence[str], None] = "7d1a3b5c9e68"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("face_images", sa.Column("rotation", sa.SmallInteger(), nullable=True))
    op.add_column("face_images", sa.Column("rotation_source", sa.String(length=16), nullable=True))
    op.add_column("faces", sa.Column("rotation", sa.SmallInteger(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("faces", "rotation")
    op.drop_column("face_images", "rotation_source")
    op.drop_column("face_images", "rotation")
