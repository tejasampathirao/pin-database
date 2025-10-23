# we write the codes using lists tuples if else conditions;

name = "teja"

print("hello,", name)


subjects = ("python", "machine learning", "embedded")

marks = [78, 90, 86]

if name.lower() == "teja":
    print("welcome to roboworks, " + name)
    
else:
    print("other user allowed")
    

print("\n  my results:")
# there print in both outputs

for i in range(len(subjects)):
    subject = subjects[i]
    score = marks[i]
      
    if score >= 90:
       grade  = "A"
   
    elif score <= 87:
       grade  = "B"
     
    else:
       grade = "C"
 # these grades are to defining user
      
    print(f"{subjects}: {score}:  Grade {grade}")
# immutable tuple is using get updated   
marks.append(88)
print("\nUpdated Marks List:", marks)