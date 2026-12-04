from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    
    name: str # ensures type safety (validation)
    # name: str = "Adi" default values
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10)

new_student = {'name': 'Aditya', 'age': 20} # this is type safe

student = Student(**new_student)

print(student)